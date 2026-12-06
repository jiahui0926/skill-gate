import json
from pathlib import Path

import numpy as np

from layer2.cache import EpisodeCache, EpisodeResult
from layer2.paired_test import (AdmissionGate, PairedEvaluator, admission_rule, calibrate_noise,
                                compare, mcnemar_exact, paired_bootstrap_ci)
from layer2.run_layer2 import main
from layer2.simulate import SimulatedRunner, fake_tasks
from layer2.skills import Skill, group_batches, library_key, load_skills

EX = Path(__file__).resolve().parents[1] / "examples" / "candidates_example.jsonl"


def R(tid, ok, tt="heat"):
    return EpisodeResult(tid, ok, 10, task_type=tt)


def test_compare_counts_fixed_and_broken():
    base = {"a": R("a", True), "b": R("b", False), "c": R("c", True), "d": R("d", False)}
    new = {"a": R("a", False), "b": R("b", True), "c": R("c", True), "d": R("d", True)}
    pr = compare(base, new)
    assert pr.fixed == ["b", "d"] and pr.broken == ["a"]
    assert pr.both_success == 1 and pr.both_fail == 0
    assert abs(pr.delta - 0.25) < 1e-9
    assert pr.per_type["heat"] == {"n": 4, "base": 2, "new": 3, "fixed": 2, "broken": 1}


def test_compare_drops_tasks_missing_on_one_side():
    pr = compare({"a": R("a", True), "b": R("b", True)}, {"a": R("a", False)})
    assert pr.n == 1 and pr.dropped == ["b"] and pr.broken == ["a"]


def test_rule():
    assert admission_rule(3, 1, 2)[0]          # fixed >= broken, broken within noise
    assert admission_rule(0, 0, 1)[0]          # neutral batch is admitted
    assert not admission_rule(1, 2, 3)[0]      # fixed < broken
    assert not admission_rule(6, 4, 2)[0]      # net positive but breaks too many


def test_mcnemar_and_bootstrap():
    assert mcnemar_exact(0, 0) == 1.0
    assert abs(mcnemar_exact(0, 6) - 2 / 64) < 1e-12
    lo, hi = paired_bootstrap_ci(np.zeros(48, bool), np.ones(48, bool))
    assert lo == hi == 1.0


def test_library_key_is_order_sensitive():
    a, b = Skill("a", "x"), Skill("b", "y")
    assert library_key([a, b]) != library_key([b, a])
    assert library_key([a]) == library_key([Skill("other-id", "x ")])


def test_cache_reuses_baseline(tmp_path):
    ev = PairedEvaluator(SimulatedRunner(), fake_tasks(), EpisodeCache(tmp_path / "e.jsonl"))
    lib = [Skill("s", "text", task_type="heat")]
    ev.outcomes(lib)
    assert ev.episodes_run == 48
    ev.outcomes(lib)
    assert ev.episodes_run == 48               # second call is free
    ev2 = PairedEvaluator(SimulatedRunner(), fake_tasks(), EpisodeCache(tmp_path / "e.jsonl"))
    ev2.outcomes(lib)
    assert ev2.episodes_run == 0               # persisted across processes


def test_crashed_episodes_are_retried_then_dropped(tmp_path):
    class Flaky:
        executor = "thread"
        def run(self, task, skills, repeat):
            if task.task_id.endswith("-0/trial_0"):
                raise RuntimeError("API down")
            return EpisodeResult(task.task_id, True, 5)
    ev = PairedEvaluator(Flaky(), fake_tasks(), EpisodeCache(None), max_retries=1)
    out = ev.outcomes([])
    assert len(out) == 42                      # 6 types x 1 always-crashing task dropped
    assert ev.episodes_run == 48 + 6


def test_noise_calibration_counts_flips():
    ev = PairedEvaluator(SimulatedRunner(noise=0.15), fake_tasks(), EpisodeCache(None))
    ne = calibrate_noise(ev, [], n_repeats=3, floor=1)
    assert len(ne.pairs) == 3
    worst = max(max(p["success_to_fail"], p["fail_to_success"]) for p in ne.pairs)
    assert ne.threshold == max(1, worst)


def test_gate_rejects_batches_with_harmful_variants_and_admits_clean_ones():
    cands = load_skills(EX)
    batches = group_batches(cands)
    ev = PairedEvaluator(SimulatedRunner(), fake_tasks(), EpisodeCache(None), workers=4)
    noise = calibrate_noise(ev, [], 2, 1)
    gate = AdmissionGate(ev, noise.threshold)
    lib, rows = gate.run_stream([], batches)
    assert rows[0]["admit"]                    # batch 0 has no harmful skill
    assert not any(r["admit"] for r in rows[1:])  # every other batch contains one
    assert all(s.kind != "harmful" for s in lib)
    # cost: 2 A/A runs + 1 run per batch (baseline of batch k+1 is reused from batch k)
    assert ev.episodes_run == 48 * (2 + len(batches))


def test_layer3_hook_receives_rejected_batch():
    seen = []
    def hook(gate, library, batch, decision):
        seen.append([s.id for s in batch])
        # toy "bisection": test each skill alone, keep the ones that pass
        return [s for s in batch if gate.test(library, [s]).admit]
    cands = load_skills(EX)
    ev = PairedEvaluator(SimulatedRunner(), fake_tasks(), EpisodeCache(None))
    gate = AdmissionGate(ev, calibrate_noise(ev, [], 2, 1).threshold, per_type_max_broken=1)
    lib, rows = gate.run_stream([], group_batches(cands), on_reject=hook)
    assert len(seen) == 3
    assert "open_01" in {s.id for s in lib}
    assert not any(s.kind == "harmful" for s in lib)


def test_per_type_guard():
    pt = {"heat": {"broken": 2}, "cool": {"broken": 0}}
    assert admission_rule(2, 2, 2, pt, None)[0]          # passes the plain rule
    assert not admission_rule(2, 2, 2, pt, 1)[0]         # guard catches concentrated damage


def test_cli_end_to_end(tmp_path):
    main(["--simulate", "--candidates", str(EX), "--out", str(tmp_path), "--workers", "4"])
    rows = [json.loads(l) for l in open(tmp_path / "decisions.jsonl")]
    assert len(rows) == 4
    assert (tmp_path / "summary.md").exists()
    assert len(load_skills(tmp_path / "final_library.jsonl")) == 6
    assert {s.id for s in load_skills(tmp_path / "rejected_for_layer3.jsonl")} >= {"heat_bad", "cool_bad"}


def test_react_runner_loop_with_fake_env_and_llm(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from layer2.agent import AgentConfig, AlfworldReactRunner
    from layer2.tasks import Task

    class Env:
        def reset(self):
            return ("banner\n\nYou are in a room. Your task is to: heat some egg and put it in countertop.",), \
                   {"won": [False], "admissible_commands": [["go to fridge 1"]]}
        def step(self, acts):
            won = acts[0] == "move egg 1 to countertop 1"   # ALFWorld 0.4 grammar; agent says "put"
            return (f"You did {acts[0]}",), [0], [won], {"won": [won], "admissible_commands": [[]]}
        def close(self): pass

    replies = iter(["think: I need the egg.", "Action: take egg 1 from fridge 1",
                    "heat egg 1 with microwave 1.", "> put egg 1 in/on countertop 1"])
    prompts = []
    def create(**kw):
        prompts.append(kw["messages"][0]["content"])
        msg = SimpleNamespace(content=next(replies))
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)],
                               usage=SimpleNamespace(model_dump=lambda: {"prompt_tokens": 100, "completion_tokens": 5}))
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    r = AlfworldReactRunner(AgentConfig(log_dir=str(tmp_path)))
    monkeypatch.setattr(r, "_make_env", lambda g, m: Env())
    monkeypatch.setattr(r, "_client", lambda: client)
    res = r.run(Task("t/trial_0", "/x", "heat"), [Skill("h", "When: heat. Steps: 1. microwave.")], 0)
    assert res.success and res.steps == 4
    assert res.extra["prompt_tokens"] == 400
    assert "### Skill 1\nWhen: heat." in prompts[0]          # spec §4.4 format
    assert len(list(tmp_path.rglob("*.json"))) == 1


# ----------------------------------------------------------------- Layer 3 ---
from layer3 import Bisector
from layer2.paired_test import Decision, PairedResult


class ScriptedGate:
    """Fake gate: a group passes iff it contains no skill in `bad`."""
    def __init__(self, bad):
        self.bad, self.calls = set(bad), []
    def test(self, library, batch):
        self.calls.append(([s.id for s in library], [s.id for s in batch]))
        ok = not any(s.id in self.bad for s in batch)
        pr = PairedResult(48, [], [] if ok else ["x"], 0, 0, 0.5, 0.5, 0.0, (0, 0), 1.0)
        return Decision(ok, "", [s.id for s in batch], len(library), 1, pr)


def _skills(n):
    return [Skill(f"s{i}", f"text {i}") for i in range(n)]


def test_bisection_finds_one_bad_skill():
    batch = _skills(8)
    gate = ScriptedGate({"s5"})
    kept = Bisector()(gate, [], batch, None)
    assert [s.id for s in kept] == ["s0", "s1", "s2", "s3", "s4", "s6", "s7"]
    assert len(gate.calls) == 6               # 2 tests per level, 3 levels for 8 skills


def test_bisection_finds_two_bad_skills_and_tests_right_half_on_grown_library():
    batch = _skills(6)
    gate = ScriptedGate({"s0", "s4"})
    kept = Bisector()(gate, [Skill("old", "old")], batch, None)
    assert {s.id for s in kept} == {"s1", "s2", "s3", "s5"}
    # every test after an admission sees the admitted skills in the library
    last_lib, _ = gate.calls[-1]
    assert {"old", "s1", "s2", "s3"} <= set(last_lib)


def test_bisection_test_limit_rejects_unresolved_groups():
    gate = ScriptedGate({"s1"})
    kept = Bisector(max_tests_per_batch=2)(gate, [], _skills(8), None)
    assert len(gate.calls) == 2                # L fails, LL fails, then the limit is hit
    assert kept == []                          # everything unresolved is rejected (safe side)


def test_cli_with_bisection_keeps_good_skills_and_drops_harmful(tmp_path):
    main(["--simulate", "--bisect", "--candidates", str(EX), "--out", str(tmp_path), "--workers", "4"])
    final = load_skills(tmp_path / "final_library.jsonl")
    assert not any(s.kind == "harmful" for s in final)
    assert len(final) > 6                      # more than Layer 2 alone kept
    trace = [json.loads(l) for l in open(tmp_path / "layer3_trace.jsonl")]
    assert trace and all(t["layer"] == 3 for t in trace)
    assert {"heat_bad", "cool_bad"} <= {s.id for s in load_skills(tmp_path / "rejected.jsonl")}


def test_split_files_store_portable_paths(tmp_path, monkeypatch):
    from layer2.tasks import Task, load_tasks, save_tasks
    root = tmp_path / "alfworld"
    g = root / "json_2.1.1" / "valid_seen" / "x" / "trial_0" / "game.tw-pddl"
    g.parent.mkdir(parents=True)
    g.write_text("{}")
    monkeypatch.setenv("ALFWORLD_DATA", str(root))
    save_tasks([Task("x/trial_0", str(g), "heat"), Task("y/trial_0", "/elsewhere/game.tw-pddl", "cool")], tmp_path / "s.json")
    raw = json.loads((tmp_path / "s.json").read_text())
    assert raw[0]["gamefile"] == "json_2.1.1/valid_seen/x/trial_0/game.tw-pddl"   # relative to the data root
    assert raw[1]["gamefile"] == "/elsewhere/game.tw-pddl"                          # outside the root: unchanged
    other = tmp_path / "other_machine"
    monkeypatch.setenv("ALFWORLD_DATA", str(other))
    assert load_tasks(tmp_path / "s.json")[0].gamefile == str(other / "json_2.1.1/valid_seen/x/trial_0/game.tw-pddl")
