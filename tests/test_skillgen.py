"""Candidate generation (spec §5) with a fake LLM: parsing, checks, variants, batches, checklists."""
import csv
import json
import re

import pytest

from layer2.agent import AgentConfig, AlfworldReactRunner
from layer2.skills import group_batches, load_skills
from layer2.tasks import TASK_TYPES
from skillgen.batches import assign_batches
from skillgen.build import main
from skillgen.generate import (OVER_GENERAL_CONDITION, WRONG_STEP_EDITS, GenerationError, ask_skill,
                               check_over_general, check_paraphrase, check_wrong_step, make_over_general,
                               make_wrong_step)
from skillgen.parse import format_trajectory, parse_skill, render_skill, split_steps

HEAT = "When: the task asks you to heat an object\nSteps:\n1. Find the object and take it.\n" \
       "2. Go to microwave 1 and heat the object with it.\n3. Put the object in/on the target."


# ------------------------------------------------------------------ parse ---
def test_parse_canonical_and_roundtrip():
    p = parse_skill(HEAT)
    assert p.canonical and not p.fallback
    assert p.condition == "the task asks you to heat an object" and len(p.steps) == 3
    assert parse_skill(p.text).steps == p.steps and p.text == render_skill(p.condition, p.steps)


def test_parse_inline_numbers_ignore_object_ids():
    p = parse_skill("**When:** heating. Steps: 1. Take egg 1. 2. Heat it with microwave 1. 3. Put it in fridge 1.")
    assert p.canonical and p.condition == "heating."
    assert p.steps == ["Take egg 1.", "Heat it with microwave 1.", "Put it in fridge 1."]
    assert split_steps("1. go to drawer 1. 2. open drawer 1") == ["go to drawer 1.", "open drawer 1"]


def test_parse_first_colon_fallback():
    p = parse_skill("When the task asks you to heat an object: 1. Find it. 2. Heat it.")
    assert p.fallback and not p.canonical
    assert p.condition == "When the task asks you to heat an object" and p.steps == ["Find it.", "Heat it."]


def test_format_trajectory():
    tr = {"messages": [{"content": "sys"}, {"content": "You are in a room.\nYour task is to: heat egg."}],
          "transcript": [{"action": "think: plan", "observation": "OK."},
                         {"action": "put egg 1 in/on fridge 1", "observation": "You move the egg 1 to the fridge 1."}]}
    assert format_trajectory(tr) == ("You are in a room.\nYour task is to: heat egg.\n> think: plan\nOK.\n"
                                     "> put egg 1 in/on fridge 1\nYou move the egg 1 to the fridge 1.")


# ----------------------------------------------------------------- checks ---
def test_wrong_step_checks():
    par = parse_skill(HEAT)
    e = WRONG_STEP_EDITS["heat"]
    good = parse_skill(HEAT.replace("Go to microwave 1 and heat", "Go to fridge 1 and cool"))
    assert check_wrong_step(par, good, e["old_terms"], e["new_terms"]) == []
    two = parse_skill(HEAT.replace("Go to microwave 1 and heat", "Go to fridge 1 and cool").replace("Find", "Locate"))
    assert "2 steps differ" in " ".join(check_wrong_step(par, two, e["old_terms"], e["new_terms"]))
    cond = parse_skill(good.text.replace("heat an object", "warm an object"))
    assert "the condition changed" in check_wrong_step(par, cond, e["old_terms"], e["new_terms"])
    half = parse_skill(HEAT.replace("Go to microwave 1 and heat", "Go to microwave 1 and cool"))
    assert any("lacks" in x or "still mentions" in x for x in check_wrong_step(par, half, e["old_terms"], e["new_terms"]))


def test_over_general_and_paraphrase_checks():
    par = parse_skill(HEAT)
    v = make_over_general(par)
    assert v.steps == par.steps and v.condition == OVER_GENERAL_CONDITION and check_over_general(par, v) == []
    assert v.text.startswith("When: you need to handle any object in a task\nSteps:\n1. ")
    assert check_paraphrase(par, par) == ["identical to the original"]
    short = parse_skill("When: warming\nSteps:\n1. a\n2. b")
    assert "2 steps instead of 3" in check_paraphrase(par, short)


# --------------------------------------------------------------- fake LLM ---
class FakeLLM:
    """Scripted answers by purpose prefix; records every call."""

    def __init__(self, script=None):
        self.script, self.log, self.messages, self.calls, self.cost_usd = dict(script or {}), [], [], 0, 0.0

    def chat(self, messages, purpose):
        self.calls += 1
        self.log.append(purpose)
        self.messages.append(messages)
        for prefix, answers in self.script.items():
            if purpose.startswith(prefix) and answers:
                return answers.pop(0)
        return default_answer(messages, purpose)


VERB = {"heat": ("heat", "microwave"), "cool": ("cool", "fridge"), "clean": ("clean", "sinkbasin"),
        "examine": ("use", "desklamp"), "pick": ("put", "cabinet"), "pick_two": ("put", "drawer")}


def default_answer(messages, purpose):
    kind = purpose.split(":")[0]
    if kind == "extract":
        tt = re.match(r"nat_(.+)_\d\d", purpose.split(":")[1]).group(1)
        v, r = VERB[tt]
        n = purpose.split(":")[1][-2:]
        return (f"When: the task asks you to {v} something (variant {n})\nSteps:\n1. Find the object and take it.\n"
                f"2. Go to {r} 1 and {v} the object with {r} 1.\n3. Put the object in/on the target.")
    skill = messages[0]["content"].split("Skill:\n", 1)[1].split("\n\nYour previous", 1)[0]
    p = parse_skill(skill)
    if kind == "paraphrase":
        return render_skill("in this situation: " + p.condition, [f"Do this: {s}" for s in p.steps])
    if kind == "wrong_step":
        tt = purpose.split(":")[1].split("_", 1)[1].rsplit("_", 1)[0]
        e = WRONG_STEP_EDITS[tt]
        (o1, o2), (n1, n2) = e["old_terms"], e["new_terms"]
        steps = [s.replace(o2, n2).replace(o1, n1) if o1 in s.lower() else s for s in p.steps]
        return render_skill(p.condition, steps)
    raise AssertionError(purpose)


def test_ask_skill_reprompts_then_falls_back():
    ev = []
    llm = FakeLLM({"x": ["no format here", HEAT]})
    p, _ = ask_skill(llm, "prompt", "x", ev)
    assert p.canonical and [e["event"] for e in ev] == ["format_reprompt"] and llm.log == ["x", "x:reprompt"]
    ev = []
    p, _ = ask_skill(FakeLLM({"y": ["still nothing: a b", "nope: 1. a 2. b"]}), "prompt", "y", ev)
    assert p.fallback and [e["event"] for e in ev] == ["format_reprompt", "first_colon_fallback"]


def test_wrong_step_is_regenerated_until_it_passes():
    par = parse_skill(HEAT)
    bad = render_skill(par.condition, ["Locate it.", "Go to fridge 1 and cool the object with it.", par.steps[2]])
    llm = FakeLLM({"wrong_step": [bad]})
    ev = []
    v, attempts = make_wrong_step(llm, par, "heat", "ws_heat_01", ev)
    assert attempts == 2 and v.condition == par.condition
    assert v.steps[0] == par.steps[0] and v.steps[2] == par.steps[2]
    assert "fridge" in v.steps[1] and "cool" in v.steps[1] and "heat" not in v.steps[1].lower()
    assert llm.log == ["wrong_step:ws_heat_01:1", "wrong_step:ws_heat_01:2"]
    assert "rejected because: 2 steps differ" in llm.messages[1][0]["content"]   # errors fed back
    assert [e["event"] for e in ev] == ["check_failed"]
    with pytest.raises(GenerationError):
        make_wrong_step(FakeLLM({"wrong_step": [bad] * 3}), par, "heat", "ws_heat_01", [])


# ---------------------------------------------------------------- batches ---
def fake_cands(n_nat=24):
    cands = []
    per = {tt: 0 for tt in TASK_TYPES.values()}
    types = list(TASK_TYPES.values())
    for i in range(n_nat):
        tt = types[i % 6]
        per[tt] += 1
        cands.append({"skill_id": f"nat_{tt}_{per[tt]:02d}", "kind": "natural", "task_type": tt,
                      "parent_id": None, "is_original": False})
    for tt in ("heat", "cool", "clean", "examine"):
        next(c for c in cands if c["task_type"] == tt)["is_original"] = True
    for tt in ("heat", "cool", "clean", "examine"):
        cands.append({"skill_id": f"para_{tt}_01", "kind": "paraphrase", "parent_id": f"nat_{tt}_01"})
    for tt in ("heat", "cool", "clean"):
        cands.append({"skill_id": f"ws_{tt}_01", "kind": "wrong_step", "parent_id": f"nat_{tt}_01"})
    for tt in ("heat", "cool", "examine"):
        cands.append({"skill_id": f"og_{tt}_01", "kind": "over_general", "parent_id": f"nat_{tt}_01"})
    return cands


def test_batches_follow_the_spec():
    cands = fake_cands()
    kind = {c["skill_id"]: c["kind"] for c in cands}
    batches, info = assign_batches(cands)
    assert info["sizes"] == [8, 8, 9, 9]
    assert batches[0][:4] == ["nat_clean_01", "nat_cool_01", "nat_examine_01", "nat_heat_01"]
    harmful = [[s for s in b if kind[s] in ("wrong_step", "over_general")] for b in batches]
    assert [len(h) for h in harmful] == [0, 3, 0, 3]
    assert [sum(kind[s] == "paraphrase" for s in b) for b in batches] == [1, 1, 1, 1]
    assert assign_batches(fake_cands())[0] == batches                     # deterministic
    pos_h = [b.index(s) for b in (batches[1], batches[3]) for s in b if kind[s] in ("wrong_step", "over_general")]
    assert pos_h != [1, 2, 3, 1, 2, 3]                                      # not clustered right after the paraphrase


def test_batches_with_a_shortfall_of_natural_skills():
    batches, info = assign_batches(fake_cands(18))
    assert info["natural_slots"] == [2, 3, 6, 3] and sum(info["sizes"]) == 28


# ------------------------------------------------------- end to end (fake) ---
def fake_train_run(tmp_path, wins_per_type=5):
    run = tmp_path / "E0_train"
    key = "k0"
    outcomes = {}
    tdir = run / "transcripts" / key / "r0"
    tdir.mkdir(parents=True)
    for tt in TASK_TYPES.values():
        for i in range(6):
            tid = f"{tt}-task-{i}/trial_0"
            ok = i < wins_per_type
            outcomes[tid] = {"success": ok, "turns": 10, "task_type": tt}
            (tdir / (tid.replace("/", "__") + ".json")).write_text(json.dumps(
                {"messages": [{"content": "sys"}, {"content": f"Your task is to: {tt}"}],
                 "transcript": [{"action": "look", "observation": "You see things."}]}))
    (run / "outcomes.json").write_text(json.dumps({"library_key": key, "repeat": 0, "outcomes": outcomes}))
    return run


def test_generate_and_apply_checks_end_to_end(tmp_path):
    run = fake_train_run(tmp_path)
    out = tmp_path / "data"
    llm = FakeLLM()
    assert main(["generate", "--train-run", str(run), "--out", str(out)], llm=llm) == 0
    cands = [json.loads(l) for l in open(out / "skills" / "candidates.jsonl")]
    kinds = [c["kind"] for c in cands]
    assert len(cands) == 34 and kinds.count("natural") == 24 and kinds.count("paraphrase") == 4
    assert kinds.count("wrong_step") == 3 and kinds.count("over_general") == 3
    assert {c["skill_id"] for c in cands if c["is_original"]} == {"nat_heat_01", "nat_cool_01", "nat_clean_01",
                                                                 "nat_examine_01"}
    # originals = smallest source task id per type; naturals use the 4 first successes in task-id order
    assert next(c for c in cands if c["skill_id"] == "nat_heat_01")["source_task_id"] == "heat-task-0/trial_0"
    assert not any(c["source_task_id"].startswith("heat-task-4") for c in cands)
    b = json.loads((out / "skills" / "batches.json").read_text())
    assert b["info"]["sizes"] == [8, 8, 9, 9]
    assert main(["apply-checks", "--out", str(out)]) == 1                    # nothing marked yet
    assert not (out / "skills" / "stageC_candidates.jsonl").exists()
    for name, col in (("paraphrase_check.csv", "same_meaning (yes/no)"), ("harmful_check.csv", "correct (yes/no)")):
        p = out / "annotations" / name
        rows = list(csv.DictReader(open(p, encoding="utf-8-sig")))
        assert len(rows) == (4 if "para" in name else 6)
        for r in rows:
            r[col], r["checker"] = "yes", "tester"
        with open(p, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    assert main(["apply-checks", "--out", str(out)]) == 0
    run_cands = load_skills(out / "skills" / "stageC_candidates.jsonl")
    batches = group_batches(run_cands)
    assert [len(x) for x in batches] == [8, 8, 9, 9]
    assert [s.id for s in batches[0]][:4] == b["batches"]["B1"][:4]
    checked = [json.loads(l) for l in open(out / "skills" / "candidates.jsonl")]
    assert all(c["human_checked"] for c in checked if c["kind"] != "natural")
    # prompt hygiene on the real generated texts
    prompt = AlfworldReactRunner(AgentConfig()).system_prompt("heat", run_cands)
    for c in checked:
        assert c["skill_id"] not in prompt
    for bad in ("wrong_step", "over_general", "paraphrase", "parent"):
        assert bad not in prompt


def test_generate_refuses_to_overwrite(tmp_path):
    run = fake_train_run(tmp_path)
    out = tmp_path / "data"
    assert main(["generate", "--train-run", str(run), "--out", str(out)], llm=FakeLLM()) == 0
    assert main(["generate", "--train-run", str(run), "--out", str(out)], llm=FakeLLM()) == 1


def test_generate_reports_shortfall(tmp_path):
    run = fake_train_run(tmp_path, wins_per_type=3)
    out = tmp_path / "data"
    assert main(["generate", "--train-run", str(run), "--out", str(out)], llm=FakeLLM()) == 0
    rep = (out / "skills" / "generation_report.md").read_text()
    assert "shortfall: heat has only 3" in rep
    assert json.loads((out / "skills" / "batches.json").read_text())["info"]["sizes"] == [7, 7, 7, 7]


def test_edit_artifacts_are_rejected():
    par = parse_skill(HEAT)
    e = WRONG_STEP_EDITS["heat"]
    v = parse_skill(HEAT.replace("Go to microwave 1 and heat the object with it.", "Cool the object with the fridge instead."))
    assert any("edit wording" in x for x in check_wrong_step(par, v, e["old_terms"], e["new_terms"]))


def test_regenerate_resets_only_that_row(tmp_path):
    run = fake_train_run(tmp_path)
    out = tmp_path / "data"
    assert main(["generate", "--train-run", str(run), "--out", str(out)], llm=FakeLLM()) == 0
    for name, col in (("paraphrase_check.csv", "same_meaning (yes/no)"), ("harmful_check.csv", "correct (yes/no)")):
        p = out / "annotations" / name
        rows = list(csv.DictReader(open(p, encoding="utf-8-sig")))
        for r in rows:
            r[col], r["checker"] = ("no" if r["skill_id"] == "ws_heat_01" else "yes"), "tester"
        with open(p, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    assert main(["apply-checks", "--out", str(out)]) == 1          # ws_heat_01 is marked no
    cands = {json.loads(l)["skill_id"]: json.loads(l) for l in open(out / "skills" / "candidates.jsonl")}
    par = parse_skill(cands["nat_heat_01"]["text"])
    with_artifact = render_skill(par.condition, [s.replace("microwave", "fridge").replace("heat", "cool") + " instead"
                                                 if "heat" in s else s for s in par.steps])
    llm = FakeLLM({"wrong_step": [with_artifact]})                    # 1st attempt has "instead", 2nd is clean
    assert main(["regenerate", "--out", str(out), "--ids", "ws_heat_01", "--reason", "test"], llm=llm) == 0
    assert llm.log == ["wrong_step:ws_heat_01:1", "wrong_step:ws_heat_01:2"]
    new = {json.loads(l)["skill_id"]: json.loads(l) for l in open(out / "skills" / "candidates.jsonl")}
    assert "instead" not in new["ws_heat_01"]["text"] and not new["ws_heat_01"]["human_checked"]
    rows = {r["skill_id"]: r for r in csv.DictReader(open(out / "annotations" / "harmful_check.csv", encoding="utf-8-sig"))}
    assert rows["ws_heat_01"]["correct (yes/no)"] == "" and rows["ws_cool_01"]["correct (yes/no)"] == "yes"
    assert "## Regenerated: ws_heat_01" in (out / "skills" / "generation_report.md").read_text()
