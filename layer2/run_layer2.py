"""CLI for Layer 2 (whole-batch paired admission test).

Real run:
    python -m layer2.run_layer2 --tasks splits/valid_seen_48.json \
        --candidates skills/candidates_after_layer1.jsonl --out results/layer2 --workers 8

Pipeline check with the fake agent (no ALFWorld, no API cost):
    python -m layer2.run_layer2 --simulate --candidates examples/candidates_example.jsonl \
        --out results/sim
"""
from __future__ import annotations

import argparse
import importlib
import json
import logging
from pathlib import Path

from .cache import EpisodeCache
from .paired_test import AdmissionGate, PairedEvaluator, calibrate_noise
from .skills import group_batches, load_skills, save_skills


def build_runner(a):
    if a.simulate:
        from .simulate import SimulatedRunner
        return SimulatedRunner(seed=a.seed)
    from .agent import AgentConfig, AlfworldReactRunner
    return AlfworldReactRunner(AgentConfig(
        model=a.model, base_url=a.base_url, api_key_env=a.api_key_env,
        max_steps=a.max_steps, show_admissible=a.show_admissible,
        log_dir=str(Path(a.out) / "transcripts"),
    ))


def load_hook(spec: str | None):
    if not spec:
        return None
    mod, fn = spec.split(":")
    return getattr(importlib.import_module(mod), fn)


def write_summary(path: Path, noise, rows, final_lib, candidates, evaluator, trace=()):
    L = ["# Layer 2 summary", ""]
    L.append(f"Noise threshold: **{noise.threshold}** (A/A flips: {noise.pairs}, "
             f"A/A success rates: {[round(x, 3) for x in noise.success_rates]}, floor {noise.floor})")
    L.append("")
    L.append("## Layer 2: whole batches")
    L.append("")
    L.append("| batch | size | base SR | new SR | Δ (95% CI) | fixed | broken | McNemar p | decision | admitted in the end |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        p = r["paired"]
        L.append(f"| {r['batch_index']} | {len(r['batch_ids'])} | {p['base_success_rate']:.3f} | "
                 f"{p['new_success_rate']:.3f} | {p['delta']:+.3f} ({p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}) | "
                 f"{p['n_fixed']} | {p['n_broken']} | {p['mcnemar_p_two_sided']:.3f} | "
                 f"{'ADMIT' if r['admit'] else 'REJECT'} | {len(r['admitted_ids'])} |")
    L.append("")
    if trace:
        L.append("## Layer 3: bisection of rejected batches")
        L.append("")
        L.append("Path: L = left half, R = right half (LR = right half of the left half).")
        L.append("")
        L.append("| rejected batch | path | skills | library size | base SR | new SR | fixed | broken | decision |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        rejected_rows = [r for r in rows if not r["admit"]]
        for t in trace:
            bi = rejected_rows[t["rejected_batch_no"]]["batch_index"]
            L.append(f"| {bi} | {t['path']} | {', '.join(t['skill_ids'])} | {t['library_size']} | "
                     f"{t['base_success_rate']:.3f} | {t['new_success_rate']:.3f} | {t['n_fixed']} | "
                     f"{t['n_broken']} | {'ADMIT' if t['admit'] else 'REJECT'} |")
        L.append("")
        for r in rejected_rows:
            L.append(f"- batch {r['batch_index']}: rescued {r['admitted_ids']}, rejected {r['rejected_ids']}")
        L.append("")
    L.append("## Result")
    L.append("")
    # Detection quality against the known labels (only meaningful with controlled variants).
    harmful = [s.id for s in candidates if s.kind == "harmful"]
    if harmful:
        final_ids = {s.id for s in final_lib}
        caught = [h for h in harmful if h not in final_ids]
        lost_good = [s.id for s in candidates if s.kind != "harmful" and s.id not in final_ids]
        L.append(f"Harmful variants kept out: {len(caught)}/{len(harmful)} "
                 f"(missed: {[h for h in harmful if h in final_ids]})")
        L.append(f"Non-harmful skills rejected as collateral: {len(lost_good)} {lost_good}")
        L.append("")
    L.append(f"Final library size: {len(final_lib)}. Layer 3 tests: {len(trace)}. "
             f"Episodes run this invocation: {evaluator.episodes_run}.")
    L.append("")
    L.append("Per-type fixed/broken for each batch:")
    for r in rows:
        L.append(f"- batch {r['batch_index']}: " + ", ".join(
            f"{t} +{d['fixed']}/-{d['broken']}" for t, d in sorted(r["paired"]["per_type"].items())))
    path.write_text("\n".join(L) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", help="JSON from `python -m layer2.tasks` (48 valid_seen tasks)")
    ap.add_argument("--candidates", required=True, help="JSONL of skills with a 'batch' field (Layer 1 output)")
    ap.add_argument("--library", help="JSONL of the starting library (default: empty)")
    ap.add_argument("--out", default="results/layer2")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--aa-repeats", type=int, default=2, help="runs of the starting library for noise")
    ap.add_argument("--noise-floor", type=int, default=1)
    ap.add_argument("--noise-threshold", type=int, help="skip calibration and use this value")
    ap.add_argument("--per-type-max-broken", type=int, default=None,
                    help="optional guard: reject if any task type has more broken tasks than this")
    ap.add_argument("--bisect", action="store_true",
                    help="Layer 3: bisect rejected batches to find the harmful skills")
    ap.add_argument("--max-bisect-tests", type=int, default=None,
                    help="limit on Layer 3 tests per rejected batch (default: no limit)")
    ap.add_argument("--on-reject", help="custom Layer 3 hook, 'module:function'")
    ap.add_argument("--simulate", action="store_true", help="fake agent, no ALFWorld/API")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="deepseek/deepseek-v3.2")
    ap.add_argument("--base-url", default="https://openrouter.ai/api/v1")
    ap.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    ap.add_argument("--max-steps", type=int, default=30)
    ap.add_argument("--show-admissible", action="store_true")
    a = ap.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(out / "layer2.log")])

    if a.simulate and not a.tasks:
        from .simulate import fake_tasks
        tasks = fake_tasks()
    else:
        from .tasks import load_tasks
        tasks = load_tasks(a.tasks)

    candidates = load_skills(a.candidates)
    batches = group_batches(candidates)
    library = load_skills(a.library) if a.library else []

    evaluator = PairedEvaluator(build_runner(a), tasks, EpisodeCache(out / "episodes.jsonl"),
                                workers=a.workers)
    if a.noise_threshold is not None:
        from .paired_test import NoiseEstimate
        noise = NoiseEstimate(a.noise_threshold, [], [], a.noise_floor)
    else:
        noise = calibrate_noise(evaluator, library, a.aa_repeats, a.noise_floor)
    (out / "noise.json").write_text(json.dumps(noise.to_dict(), indent=1))
    logging.info("noise threshold = %d (%s)", noise.threshold, noise.pairs)

    gate = AdmissionGate(evaluator, noise.threshold, a.per_type_max_broken)
    bisector = None
    hook = load_hook(a.on_reject)
    if a.bisect:
        from layer3 import Bisector
        bisector = hook = Bisector(a.max_bisect_tests)
    final_lib, rows = gate.run_stream(library, batches, on_reject=hook)
    trace = bisector.trace if bisector else []
    with open(out / "layer3_trace.jsonl", "w") as f:
        for t in trace:
            f.write(json.dumps(t) + "\n")

    with open(out / "decisions.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    save_skills(final_lib, out / "final_library.jsonl")
    rejected = [s for r in rows for s in candidates if s.id in r["rejected_ids"]]
    save_skills(rejected, out / ("rejected.jsonl" if a.bisect else "rejected_for_layer3.jsonl"))
    write_summary(out / "summary.md", noise, rows, final_lib, candidates, evaluator, trace)
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
