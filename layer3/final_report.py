"""Stage D report: final libraries on test_134 (spec §8.2, §9.5 T3).

    python -m layer3.final_report --out results/stageD/report.md

Reads results/stageD/<name>/outcomes.json, the libraries in results/stageD/libraries/, the
episode cache (prompt tokens, cost) and the stage C decision files (validation cost).
Paired bootstrap: B = 10,000, seed 0 (spec §10). Test outcomes are reported only; they drive
no decision.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from layer2.cache import EpisodeResult
from layer2.paired_test import compare
from layer2.skills import load_skills

NAMES = ["vanilla", "S0", "S2", "S3", "R0", "R1"]
DESC = {"vanilla": "no skills", "S0": "admit all", "S2": "batch test (Layer 2)",
        "S3": "batch test + bisection (Layer 2+3)", "R0": "random pruning to |S3|, seed 0",
        "R1": "random pruning to |S3|, seed 1"}
HARMFUL = ("wrong_step", "over_general")
TYPES = ["pick", "examine", "clean", "heat", "cool", "pick_two"]


def load_outcomes(d: Path):
    oc = json.loads((d / "outcomes.json").read_text())
    return oc["library_key"], {t: EpisodeResult(t, o["success"], o["turns"], task_type=o["task_type"])
                               for t, o in oc["outcomes"].items()}


def val_cost(stage_c: Path, name: str):
    """Paired tests and val library runs used for admission decisions (see layer3.report)."""
    d = stage_c / f"stageC_{name}"
    if not (d / "decisions.jsonl").exists():
        return None
    tests = sum(1 for _ in open(d / "decisions.jsonl"))
    if (d / "layer3_trace.jsonl").exists():
        tests += sum(1 for _ in open(d / "layer3_trace.jsonl"))
    return tests, 48 * (tests + 1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-d", default="results/stageD")
    ap.add_argument("--stage-c", default="results")
    ap.add_argument("--cache", default="results/episodes.jsonl")
    ap.add_argument("--out", default="results/stageD/report.md")
    a = ap.parse_args(argv)
    D = Path(a.stage_d)
    runs, keys = {}, {}
    for n in NAMES:
        keys[n], runs[n] = load_outcomes(D / n)
    libs = {n: (load_skills(D / "libraries" / f"{n}.jsonl") if n != "vanilla" else []) for n in NAMES}
    tasks = set(runs["vanilla"])
    eps = {}
    for line in open(a.cache):
        r = json.loads(line)
        if r["task_id"] in tasks and r["repeat"] == 0:
            for n in NAMES:
                if r["library_key"] == keys[n]:
                    eps.setdefault(n, []).append(r)

    base = runs["vanilla"]
    L = ["# Stage D: final libraries on test_134", "",
         "Each library was run once on the 134 valid_unseen tasks (OpenRouter deepseek/deepseek-v3.2, baidu/fp8, "
         "temperature 0, 30 turns). Δ and CI: paired bootstrap against vanilla over tasks (B = 10,000, seed 0). "
         "p: exact McNemar. Test outcomes drove no decision.", "",
         "| method | skills | harmful in library | test SR | Δ vs vanilla [95% CI] | repaired / regressed | "
         "McNemar p | prompt tokens / call | val paired tests (episodes) | test cost |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    rows_csv = []
    for n in NAMES:
        r = runs[n]
        pr = compare(base, r)
        e = eps.get(n, [])
        ptok = (sum(x["extra"]["prompt_tokens"] for x in e) / max(1, sum(x["extra"]["llm_calls"] for x in e)))
        cost = sum(x["extra"].get("cost_usd") or 0 for x in e)
        harm = [s.id for s in libs[n] if s.kind in HARMFUL]
        vc = val_cost(Path(a.stage_c), n)
        vcs = f"{vc[0]} ({vc[1]})" if vc else ("0" if n in ("vanilla", "S0") else "0 (uses |S3|)")
        sr = float(np.mean([x.success for x in r.values()]))
        delta = "—" if n == "vanilla" else f"{pr.delta * 100:+.1f} [{pr.ci95[0] * 100:+.1f}, {pr.ci95[1] * 100:+.1f}]"
        rr = "—" if n == "vanilla" else f"{pr.n_fixed} / {pr.n_broken}"
        p = "—" if n == "vanilla" else f"{pr.mcnemar_p_two_sided:.3f}"
        L.append(f"| **{n}** ({DESC[n]}) | {len(libs[n])} | {len(harm)}/6 | **{sr * 100:.1f}%** | {delta} | {rr} | {p} | "
                 f"{ptok:,.0f} | {vcs} | ${cost:.2f} |")
        rows_csv.append({"method": n, "description": DESC[n], "n_skills": len(libs[n]), "harmful": len(harm),
                         "harmful_ids": " ".join(harm), "test_sr": round(sr, 4),
                         "delta_vs_vanilla": round(pr.delta, 4), "ci_lo": round(pr.ci95[0], 4),
                         "ci_hi": round(pr.ci95[1], 4), "repaired": pr.n_fixed, "regressed": pr.n_broken,
                         "mcnemar_p": round(pr.mcnemar_p_two_sided, 4), "prompt_tokens_per_call": round(ptok),
                         "val_paired_tests": vc[0] if vc else 0, "val_episodes": vc[1] if vc else 0,
                         "test_cost_usd": round(cost, 3)})

    L += ["", "## By task type (successes / tasks)", "", "| method | " + " | ".join(TYPES) + " |",
          "|---|" + "---|" * len(TYPES)]
    for n in NAMES:
        r = runs[n]
        L.append(f"| {n} | " + " | ".join(
            f"{sum(x.success for x in r.values() if x.task_type == t)}/{sum(x.task_type == t for x in r.values())}"
            for t in TYPES) + " |")

    L += ["", "## Head-to-head (paired over the same 134 tasks)", "",
          "| comparison | Δ SR [95% CI] | wins / losses (tasks) | McNemar p |", "|---|---|---|---|"]
    for x, y in [("S3", "S0"), ("S3", "S2"), ("S3", "R0"), ("S3", "R1"), ("S2", "S0"), ("R0", "S0"), ("R1", "S0")]:
        pr = compare(runs[y], runs[x])
        L.append(f"| {x} vs {y} | {pr.delta * 100:+.1f} [{pr.ci95[0] * 100:+.1f}, {pr.ci95[1] * 100:+.1f}] | "
                 f"{pr.n_fixed} / {pr.n_broken} | {pr.mcnemar_p_two_sided:.3f} |")
    Path(a.out).write_text("\n".join(L) + "\n")
    with open(Path(a.out).with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_csv[0]))
        w.writeheader()
        w.writerows(rows_csv)
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
