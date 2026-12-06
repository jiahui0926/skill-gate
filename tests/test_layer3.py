"""Tests for Layer 3 as specified (spec §7.3, unit tests 4 and 5) and the run plumbing it needs."""
import json
from itertools import combinations
from statistics import mean

import pytest

from layer2.budget import BudgetedEvaluator, BudgetExceeded, episode_cost
from layer2.cache import EpisodeCache, EpisodeResult
from layer2.paired_test import (AdmissionGate, Decision, PairedEvaluator, PairedResult,
                                admission_rule, compare, flip_noise_f, NoiseEstimate, spec_k)
from layer2.run_layer2 import main
from layer2.simulate import SimulatedRunner, fake_tasks
from layer2.skills import Skill, library_key, load_skills
from layer3 import SpecBisector, screen_batch

from .test_layer2 import EX


# ------------------------------------------------------------- spec test 4 ---
def _outcomes(bits, tt="heat"):
    return {f"t{i}": EpisodeResult(f"t{i}", bool(b), 10, task_type=tt) for i, b in enumerate(bits)}


def _decide(base_bits, new_bits, k):
    pr = compare(_outcomes(base_bits), _outcomes(new_bits))
    return pr.n_fixed, pr.n_broken, admission_rule(pr.n_fixed, pr.n_broken, k)[0]


@pytest.mark.parametrize("base,new,repaired,regressed,acc_k1,acc_k2", [
    ([1, 1, 0, 0, 1], [1, 1, 0, 0, 1], 0, 0, True, True),      # identical runs
    ([1, 1, 0, 0, 1], [1, 0, 1, 1, 1], 2, 1, True, True),      # net +1, one regression
    ([1, 1, 0, 0, 1], [0, 0, 1, 1, 1], 2, 2, False, True),     # tie, 2 regressions
    ([1, 1, 0, 0, 0], [0, 0, 1, 1, 1], 3, 2, False, True),     # net +1, 2 regressions
    ([1, 1, 0, 1, 1], [0, 0, 1, 1, 1], 1, 2, False, False),    # net negative
    ([1, 0, 0, 0, 0], [0, 0, 0, 0, 0], 0, 1, False, False),    # only a regression
    ([1, 1, 1, 0, 0, 0, 0, 0], [0, 0, 0, 1, 1, 1, 1, 1], 5, 3, False, False),  # net +2 but 3 regressions
])
def test_admission_rule_on_hand_made_vectors(base, new, repaired, regressed, acc_k1, acc_k2):
    for k, expected in ((1, acc_k1), (2, acc_k2)):
        r, g, ok = _decide(base, new, k)
        assert (r, g) == (repaired, regressed)
        assert ok is expected, f"k={k}"


def test_spec_k_and_flip_count():
    assert [spec_k(f) for f in range(7)] == [1, 1, 1, 2, 2, 3, 3]
    ne = NoiseEstimate(3, [{"runs": [0, 1], "success_to_fail": 3, "fail_to_success": 2}], [], 1)
    assert flip_noise_f(ne) == 5 and spec_k(flip_noise_f(ne)) == 3
    assert flip_noise_f(NoiseEstimate(1, [], [], 1)) is None


# ------------------------------------------------------------- spec test 5 ---
class OracleGate:
    """Accepts a subset iff it has no harmful skill and no forbidden pair.
    Accepted: repaired = regressed = 0; rejected: repaired = 0, regressed = k + 1."""

    def __init__(self, harmful=(), forbidden=(), k=1):
        self.harmful, self.forbidden, self.k = set(harmful), [set(p) for p in forbidden], k
        self.calls = []

    def test(self, library, subset):
        ids = [s.id for s in subset]
        self.calls.append(([s.id for s in library], ids))
        bad = bool(set(ids) & self.harmful) or any(p <= set(ids) for p in self.forbidden)
        broken = [f"x{i}" for i in range(self.k + 1)] if bad else []
        pr = PairedResult(48, [], broken, 0, 0, 0.5, 0.5, 0.0, (0.0, 0.0), 1.0)
        ok, why = admission_rule(pr.n_fixed, pr.n_broken, self.k)
        assert ok is (not bad)
        return Decision(ok, why, ids, len(library), self.k, pr)


def _batch(n):
    return [Skill(str(i), f"skill text {i}") for i in range(1, n + 1)]


def _ids(skills):
    return [int(s.id) for s in skills]


SPEC_TABLE = [
    # harmful, forbidden pairs, admitted, distinct subsets tested, interaction
    ((), (), [1, 2, 3, 4, 5, 6, 7, 8], 1, False),
    ((3, 6), (), [1, 2, 4, 5, 7, 8], 12, False),
    ((), ((2, 7),), [1, 2, 3, 4], 3, True),
    ((3,), ((2, 7),), [4, 5, 6, 7, 8], 10, True),
]


@pytest.mark.parametrize("harmful,forbidden,admitted,n_tested,interaction", SPEC_TABLE)
@pytest.mark.parametrize("k", [1, 2])
def test_screen_batch_reproduces_spec_table(harmful, forbidden, admitted, n_tested, interaction, k):
    gate = OracleGate({str(h) for h in harmful}, [{str(a), str(b)} for a, b in forbidden], k)
    lib = [Skill("old", "an old skill")]
    res = screen_batch(gate, lib, _batch(8))
    assert _ids(res.admitted) == admitted
    assert res.n_subsets_tested == n_tested
    assert len(gate.calls) == n_tested                       # no subset is tested twice
    assert (res.interaction is not None) is interaction
    assert all(L == ["old"] for L, _ in gate.calls)          # always against the same L_ref
    for _, ids in gate.calls:                                # subsets stay in batch order
        assert [int(i) for i in ids] == sorted(int(i) for i in ids)


def test_screen_batch_logs_culprits_depth_and_phases():
    res = screen_batch(OracleGate({"3", "6"}), [], _batch(8))
    assert res.culprits == ["3", "6"] and res.max_depth == 3
    phases = [r["phase"] for r in res.tests]
    assert phases[0] == "root" and phases[-1] == "combined" and set(phases[1:-1]) == {"bisect"}
    res = screen_batch(OracleGate({"3"}, [{"2", "7"}]), [], _batch(8))
    assert [r["phase"] for r in res.tests][-2:] == ["merge", "merge"]
    assert res.interaction["maximal_nodes"] == [["1", "2"], ["4"], ["5", "6", "7", "8"]]
    assert res.interaction["fallback_admitted"] == ["4", "5", "6", "7", "8"]


def test_odd_split_puts_the_smaller_half_left():
    gate = OracleGate({"1"})
    screen_batch(gate, [], _batch(9))
    tested = [ids for _, ids in gate.calls]
    assert tested[1] == ["1", "2", "3", "4"] and ["5", "6", "7", "8", "9"] in tested


@pytest.mark.parametrize("n,lo,hi,avg", [(8, 10, 14, 12.86), (9, 10, 16, 13.86)])
def test_cost_over_all_placements_of_three_harmful_skills(n, lo, hi, avg):
    counts = [screen_batch(OracleGate({str(i) for i in c}), [], _batch(n)).n_subsets_tested
              for c in combinations(range(1, n + 1), 3)]
    assert (min(counts), max(counts)) == (lo, hi)
    assert round(mean(counts), 2) == avg


def test_hook_reuses_the_layer2_root_decision():
    gate = OracleGate({"3", "6"})
    batch = _batch(8)
    root = gate.test([], batch)
    gate.calls.clear()
    hook = SpecBisector()
    kept = hook(gate, [], batch, root)
    assert _ids(kept) == [1, 2, 4, 5, 7, 8]
    assert len(gate.calls) == 11                             # 12 subsets minus the root
    assert hook.batches[0]["subsets_tested"] == 12 and hook.batches[0]["layer3_tests"] == 11
    assert all(t["layer"] == 3 and t["phase"] != "root" for t in hook.trace)


def test_empty_admission_skips_combined_check():
    gate = OracleGate({"1", "2"})
    res = screen_batch(gate, [], _batch(2))
    assert res.admitted == [] and res.n_subsets_tested == 3 and res.interaction is None


def test_duplicate_ids_rejected():
    with pytest.raises(ValueError):
        screen_batch(OracleGate(), [], [Skill("a", "x"), Skill("a", "y")])


# ----------------------------------------------- with the real paired test ---
def test_episode_accounting_and_next_round_baseline_is_cached():
    cands = load_skills(EX)
    batch1 = [s for s in cands if s.batch == 1]               # contains 2 harmful variants
    ev = PairedEvaluator(SimulatedRunner(), fake_tasks(), EpisodeCache(None))
    gate = AdmissionGate(ev, noise_threshold=1)
    root = gate.test([], batch1)
    assert not root.admit
    before = ev.episodes_run
    res = screen_batch(gate, [], batch1, root_decision=root)
    l3_rows = [r for r in res.tests if r["phase"] != "root"]
    assert sum(r["episodes_new"] for r in l3_rows) == ev.episodes_run - before == 48 * len(l3_rows)
    assert not any(s.kind == "harmful" for s in res.admitted)
    n = ev.episodes_run
    ev.outcomes(res.admitted)                                 # next round's L_ref
    assert ev.episodes_run == n


def test_cli_spec_bisection_outputs(tmp_path):
    assert main(["--simulate", "--bisect", "--candidates", str(EX), "--out", str(tmp_path)]) == 0
    final = load_skills(tmp_path / "final_library.jsonl")
    assert not any(s.kind == "harmful" for s in final)
    l3 = [json.loads(l) for l in open(tmp_path / "layer3_batches.jsonl")]
    rows = [json.loads(l) for l in open(tmp_path / "decisions.jsonl")]
    assert len(l3) == sum(not r["admit"] for r in rows)
    for b, r in zip(l3, [r for r in rows if not r["admit"]]):
        assert b["admitted_ids"] == r["admitted_ids"] and b["subsets_tested"] >= 3
    noise = json.loads((tmp_path / "noise.json").read_text())
    assert noise["rule"] == "spec" and noise["threshold"] == spec_k(noise["f_total_flips_runs_0_1"])
    assert "Layer 3 diagnostics" in (tmp_path / "summary.md").read_text()


def test_strategies_share_the_cache(tmp_path):
    cache = str(tmp_path / "episodes.jsonl")
    main(["--simulate", "--candidates", str(EX), "--out", str(tmp_path / "S2"), "--cache", cache])
    n_s2 = sum(1 for _ in open(cache))
    main(["--simulate", "--bisect", "--candidates", str(EX), "--out", str(tmp_path / "S3"), "--cache", cache])
    n_both = sum(1 for _ in open(cache))
    fresh = tmp_path / "fresh.jsonl"
    main(["--simulate", "--bisect", "--candidates", str(EX), "--out", str(tmp_path / "S3b"), "--cache", str(fresh)])
    n_s3_alone = sum(1 for _ in open(fresh))
    assert n_both - n_s2 < n_s3_alone                         # A/A and shared root tests were reused
    a = [json.loads(l) for l in open(tmp_path / "S3" / "decisions.jsonl")]
    b = [json.loads(l) for l in open(tmp_path / "S3b" / "decisions.jsonl")]
    assert [r["admitted_ids"] for r in a] == [r["admitted_ids"] for r in b]


def test_sequential_mode_still_available(tmp_path):
    main(["--simulate", "--bisect", "--bisect-mode", "sequential", "--candidates", str(EX),
          "--out", str(tmp_path)])
    assert not (tmp_path / "layer3_batches.jsonl").exists()
    assert not any(s.kind == "harmful" for s in load_skills(tmp_path / "final_library.jsonl"))


# ------------------------------------------------------------------ budget ---
def test_episode_cap_stops_cleanly_and_resumes(tmp_path):
    cache = str(tmp_path / "episodes.jsonl")
    args = ["--simulate", "--bisect", "--candidates", str(EX), "--cache", cache]
    assert main(args + ["--out", str(tmp_path / "a"), "--max-episodes", "150"]) == 2
    assert not (tmp_path / "a" / "final_library.jsonl").exists()   # no partial strategy results
    n_partial = sum(1 for _ in open(cache))
    assert 0 < n_partial <= 150
    assert main(args + ["--out", str(tmp_path / "b")]) == 0
    fresh = str(tmp_path / "fresh.jsonl")
    main(["--simulate", "--bisect", "--candidates", str(EX), "--cache", fresh, "--out", str(tmp_path / "c")])
    assert sum(1 for _ in open(cache)) == sum(1 for _ in open(fresh))   # nothing was run twice


class PricedRunner(SimulatedRunner):
    def run(self, task, skills, repeat):
        r = super().run(task, skills, repeat)
        r.extra = {"prompt_tokens": 50_000, "completion_tokens": 1_000}
        return r


def test_budget_cap_counts_spend_already_in_the_cache(tmp_path):
    per_ep = episode_cost({"prompt_tokens": 50_000, "completion_tokens": 1_000}, 0.26, 0.38)
    cache = EpisodeCache(tmp_path / "e.jsonl")
    # With no priced episodes yet, the guard uses the (conservative) prior estimate.
    with pytest.raises(BudgetExceeded):
        BudgetedEvaluator(PricedRunner(), fake_tasks(), cache, budget_usd=40 * per_ep,
                          est_episode_usd=per_ep).outcomes([])
    ev = BudgetedEvaluator(PricedRunner(), fake_tasks(), cache, budget_usd=100 * per_ep,
                           est_episode_usd=per_ep)
    ev.outcomes([])
    assert ev.spent_usd == pytest.approx(48 * per_ep)
    with pytest.raises(BudgetExceeded):                       # 48 + 48 + 48 > 100
        ev.outcomes([Skill("a", "x")])
        ev.outcomes([Skill("b", "y")])
    ev2 = BudgetedEvaluator(PricedRunner(), fake_tasks(), EpisodeCache(tmp_path / "e.jsonl"),
                            budget_usd=100 * per_ep)          # estimate now comes from real usage
    assert ev2.spent_usd == pytest.approx(ev.spent_usd)       # cumulative across processes
    with pytest.raises(BudgetExceeded):
        ev2.outcomes([Skill("c", "z")])
    ev2.outcomes([])                                          # fully cached runs are always allowed
