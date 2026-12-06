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
import os
import sys
from pathlib import Path

from .budget import BudgetedEvaluator, BudgetExceeded
from .cache import EpisodeCache
from .paired_test import AdmissionGate, calibrate_noise, flip_noise_f, spec_k
from .skills import HARMFUL_KINDS, group_batches, load_skills, save_skills


# Fallback prices (USD per million tokens: input cache miss, input cache hit, output), used only
# when the response carries no cost. OpenRouter reports cost per call; DeepSeek does not.
# deepseek-flash: peak-hour prices from api-docs.deepseek.com (2026-12), i.e. conservative.
PRICES = {"openrouter": (0.28, 0.028, 0.42), "deepseek": (0.30, 0.006, 1.20)}


def load_dotenv(path: Path) -> None:
    """Minimal .env reader (KEY=VALUE lines); never overrides variables already set."""
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip().removeprefix("export ").strip(), v.strip().strip('"').strip("'"))


def build_runner(a):
    if a.simulate:
        from .simulate import SimulatedRunner
        return SimulatedRunner(seed=a.seed)
    from .agent import PROVIDERS, AgentConfig, AlfworldReactRunner
    preset = PROVIDERS[a.provider]
    extra_body = json.loads(json.dumps(preset["extra_body"]))
    if a.pin_provider:
        if a.provider != "openrouter":
            raise SystemExit("--pin-provider only applies to --provider openrouter")
        extra_body["provider"] = {"order": [a.pin_provider], "allow_fallbacks": False,
                                  "require_parameters": True}
    return AlfworldReactRunner(AgentConfig(
        model=a.model or preset["model"], base_url=a.base_url or preset["base_url"],
        api_key_env=a.api_key_env or preset["api_key_env"], extra_body=extra_body,
        max_steps=a.max_steps, show_admissible=a.show_admissible,
        log_dir=str(Path(a.out) / "transcripts"),
    ))


def load_hook(spec: str | None):
    if not spec:
        return None
    mod, fn = spec.split(":")
    return getattr(importlib.import_module(mod), fn)


def write_summary(path: Path, noise, rows, final_lib, candidates, evaluator, trace=(),
                  l3_batches=(), noise_note=""):
    L = ["# Layer 2 summary", ""]
    L.append(f"Noise threshold: **{noise.threshold}** {noise_note}(A/A flips: {noise.pairs}, "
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
    if l3_batches:
        L.append("## Layer 3 diagnostics (spec §7.3)")
        L.append("")
        L.append("Subsets tested includes the Layer 2 root test. Every test is against the same L_ref.")
        L.append("")
        L.append("| rejected batch | size | subsets tested | max depth | new episodes | culprits | interaction | admitted |")
        L.append("|---|---|---|---|---|---|---|---|")
        rejected_rows = [r for r in rows if not r["admit"]]
        for b in l3_batches:
            bi = rejected_rows[b["rejected_batch_no"]]["batch_index"]
            inter = "yes" if b["interaction"] else "no"
            L.append(f"| {bi} | {len(b['batch_ids'])} | {b['subsets_tested']} | {b['max_depth']} | "
                     f"{b['episodes_new']} | {', '.join(b['culprits']) or '-'} | {inter} | "
                     f"{', '.join(b['admitted_ids']) or '-'} |")
        L.append("")
    L.append("## Result")
    L.append("")
    # Detection quality against the known labels (only meaningful with controlled variants).
    harmful = [s.id for s in candidates if s.kind in HARMFUL_KINDS]
    if harmful:
        final_ids = {s.id for s in final_lib}
        caught = [h for h in harmful if h not in final_ids]
        lost_good = [s.id for s in candidates if s.kind not in HARMFUL_KINDS and s.id not in final_ids]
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


def add_agent_args(ap) -> None:
    """Arguments shared by every command that runs the agent (run_layer2, run_library)."""
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cache", help="episode cache file, shared across strategies (default: <out>/episodes.jsonl)")
    ap.add_argument("--budget-usd", type=float, default=None,
                    help="cumulative cost cap over everything in the cache file (default: none)")
    ap.add_argument("--max-episodes", type=int, default=None, help="cap on new episodes in this invocation")
    ap.add_argument("--price-in", type=float, default=None,
                    help="USD per million input tokens (cache miss); default from --provider")
    ap.add_argument("--price-cache", type=float, default=None,
                    help="USD per million cache-hit input tokens; default from --provider")
    ap.add_argument("--price-out", type=float, default=None,
                    help="USD per million output tokens; default from --provider")
    ap.add_argument("--est-episode-usd", type=float, default=0.03,
                    help="cost estimate per episode until real token counts are available")
    ap.add_argument("--simulate", action="store_true", help="fake agent, no ALFWorld/API")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--provider", choices=["openrouter", "deepseek"], default="openrouter",
                    help="API preset (model, base URL, key variable, thinking off); see layer2/agent.py")
    ap.add_argument("--pin-provider", default=None,
                    help="OpenRouter only: serve every call from this provider slug, no fallbacks")
    ap.add_argument("--model", default=None, help="override the preset's model id")
    ap.add_argument("--base-url", default=None, help="override the preset's base URL")
    ap.add_argument("--api-key-env", default=None,
                    help="override the NAME of the env variable holding the key")
    ap.add_argument("--max-steps", type=int, default=30)
    ap.add_argument("--show-admissible", action="store_true")


def finish_agent_args(a) -> None:
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    pin, pcache, pout = PRICES[a.provider]
    a.price_in = pin if a.price_in is None else a.price_in
    a.price_cache = pcache if a.price_cache is None else a.price_cache
    a.price_out = pout if a.price_out is None else a.price_out


def make_evaluator(a, tasks, out: Path) -> BudgetedEvaluator:
    return BudgetedEvaluator(
        build_runner(a), tasks, EpisodeCache(a.cache or out / "episodes.jsonl"), workers=a.workers,
        budget_usd=a.budget_usd, max_episodes=a.max_episodes, price_in=a.price_in,
        price_out=a.price_out, price_cache=a.price_cache, est_episode_usd=a.est_episode_usd)


def write_aa_summary(path: Path, evaluator, library, n_repeats, noise, noise_info):
    """A/A report: success rate per run and per type, flipped tasks, f and k, turns, cost."""
    import numpy as np
    from .budget import episode_cost
    runs = [evaluator.outcomes(library, repeat=r) for r in range(n_repeats)]
    types = sorted({r.task_type for run in runs for r in run.values()})
    L = ["# A/A noise calibration", "",
         f"Library: {len(library)} skills. Tasks: {len(evaluator.tasks)}. Repeats: {n_repeats}.", ""]
    L.append("| run | n | success rate | avg turns | " + " | ".join(types) + " | cost USD |")
    L.append("|---|---|---|---|" + "---|" * len(types) + "---|")
    for i, run in enumerate(runs):
        rs = list(run.values())
        per = [f"{sum(r.success for r in rs if r.task_type == t)}/{sum(r.task_type == t for r in rs)}" for t in types]
        cost = sum(episode_cost(r.extra, evaluator.price_in, evaluator.price_out, evaluator.price_cache) for r in rs)
        L.append(f"| {i} | {len(rs)} | {np.mean([r.success for r in rs]):.3f} | "
                 f"{np.mean([r.steps for r in rs]):.1f} | " + " | ".join(per) + f" | {cost:.3f} |")
    L.append("")
    if n_repeats >= 2:
        a, b = runs[0], runs[1]
        common = [t for t in a if t in b]
        s2f = [t for t in common if a[t].success and not b[t].success]
        f2s = [t for t in common if not a[t].success and b[t].success]
        L.append(f"Flips between run 0 and run 1: **f = {len(s2f) + len(f2s)}** "
                 f"(success→fail {len(s2f)}, fail→success {len(f2s)}) out of {len(common)} paired tasks.")
        L.append(f"Spec k = max(1, ceil(f/2)) = **{noise_info.get('k_spec')}**; "
                 f"threshold in use = {noise.threshold} (rule: {noise_info.get('rule')}).")
        L.append("")
        for name, ids in (("success→fail", s2f), ("fail→success", f2s)):
            for t in ids:
                L.append(f"- {name}: `{t}` ({a[t].task_type}; turns {a[t].steps} → {b[t].steps})")
        same_turns = sum(a[t].steps == b[t].steps and a[t].success == b[t].success for t in common)
        L.append("")
        L.append(f"Tasks with the same outcome and the same number of turns in both runs: {same_turns}/{len(common)}.")
        L.append("")
    sr0 = float(np.mean([r.success for r in runs[0].values()])) if runs and runs[0] else float("nan")
    infra = sum(1 for run in runs for t in evaluator.tasks if t.task_id not in run)
    L.append(f"Headroom check (spec §13: stop if the no-skill val SR is below 0.20 or above 0.90): "
             f"run 0 SR = {sr0:.3f} → {'OK' if 0.2 <= sr0 <= 0.9 else 'STOP AND REPORT'}.")
    L.append(f"Tasks missing because of infrastructure failures: {infra} "
             f"(spec: stop if above 5% of episodes).")
    path.write_text("\n".join(L) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", help="JSON from `python -m layer2.tasks` (48 valid_seen tasks)")
    ap.add_argument("--candidates", help="JSONL of skills with a 'batch' field (Layer 1 output)")
    ap.add_argument("--aa-only", action="store_true",
                    help="only run the A/A noise calibration on the starting library and write aa_summary.md")
    ap.add_argument("--library", help="JSONL of the starting library (default: empty)")
    ap.add_argument("--out", default="results/layer2")
    ap.add_argument("--aa-repeats", type=int, default=2, help="runs of the starting library for noise")
    ap.add_argument("--noise-floor", type=int, default=1)
    ap.add_argument("--noise-threshold", type=int, help="skip calibration and use this value")
    ap.add_argument("--per-type-max-broken", type=int, default=None,
                    help="optional guard: reject if any task type has more broken tasks than this")
    ap.add_argument("--noise-rule", choices=["spec", "one-direction"], default="spec",
                    help="spec: k = max(1, ceil(f/2)), f = total flips between A/A runs 0 and 1 (spec 7.2); "
                         "one-direction: max(floor, largest one-direction flip count)")
    ap.add_argument("--bisect", action="store_true",
                    help="Layer 3: bisect rejected batches to find the harmful skills")
    ap.add_argument("--bisect-mode", choices=["spec", "sequential"], default="spec",
                    help="spec: screen_batch of spec 7.3 (fixed L_ref, combined check); "
                         "sequential: the earlier Bisector (right half tested on top of the admitted left half)")
    ap.add_argument("--max-bisect-tests", type=int, default=None,
                    help="sequential mode only: limit on Layer 3 tests per rejected batch (default: no limit)")
    ap.add_argument("--on-reject", help="custom Layer 3 hook, 'module:function'")
    add_agent_args(ap)
    a = ap.parse_args(argv)
    finish_agent_args(a)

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

    if not a.candidates and not a.aa_only:
        ap.error("--candidates is required (unless --aa-only)")
    candidates = load_skills(a.candidates) if a.candidates else []
    batches = group_batches(candidates) if candidates else []
    library = load_skills(a.library) if a.library else []

    evaluator = make_evaluator(a, tasks, out)
    try:
        return _run(a, out, evaluator, candidates, batches, library)
    except BudgetExceeded as e:
        msg = (f"STOPPED: {e}. Episodes run this invocation: {evaluator.episodes_run}, "
               f"cumulative spent: ${evaluator.spent_usd:.2f}. Everything run so far is cached; "
               f"rerun the same command after raising the cap to resume. No partial results written.")
        logging.error(msg)
        print(msg, file=sys.stderr)
        return 2


def _run(a, out, evaluator, candidates, batches, library):
    noise_note = ""
    if a.noise_threshold is not None:
        from .paired_test import NoiseEstimate
        noise = NoiseEstimate(a.noise_threshold, [], [], a.noise_floor)
        noise_info = {"rule": "given"}
        noise_note = "(given) "
    else:
        noise = calibrate_noise(evaluator, library, a.aa_repeats, a.noise_floor)
        f = flip_noise_f(noise)
        noise_info = {"rule": a.noise_rule, "f_total_flips_runs_0_1": f,
                      "k_spec": spec_k(f) if f is not None else None,
                      "threshold_one_direction": noise.threshold}
        if a.noise_rule == "spec":
            if f is None:
                raise SystemExit("--noise-rule spec needs --aa-repeats >= 2 (or pass --noise-threshold)")
            noise.threshold = spec_k(f)
            noise_note = f"(spec: f = {f}, k = max(1, ceil(f/2))) "
    (out / "noise.json").write_text(json.dumps({**noise.to_dict(), **noise_info}, indent=1))
    logging.info("noise threshold = %d (%s)", noise.threshold, noise_info)
    if a.aa_only:
        write_aa_summary(out / "aa_summary.md", evaluator, library, a.aa_repeats, noise, noise_info)
        print((out / "aa_summary.md").read_text())
        return 0

    gate = AdmissionGate(evaluator, noise.threshold, a.per_type_max_broken)
    bisector = None
    hook = load_hook(a.on_reject)
    if a.bisect:
        from layer3 import Bisector, SpecBisector
        bisector = hook = SpecBisector() if a.bisect_mode == "spec" else Bisector(a.max_bisect_tests)
    final_lib, rows = gate.run_stream(library, batches, on_reject=hook)
    trace = bisector.trace if bisector else []
    l3_batches = getattr(bisector, "batches", [])
    with open(out / "layer3_trace.jsonl", "w") as f:
        for t in trace:
            f.write(json.dumps(t) + "\n")
    if a.bisect and a.bisect_mode == "spec":
        with open(out / "layer3_batches.jsonl", "w") as f:
            for b in l3_batches:
                f.write(json.dumps(b) + "\n")

    with open(out / "decisions.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    save_skills(final_lib, out / "final_library.jsonl")
    rejected = [s for r in rows for s in candidates if s.id in r["rejected_ids"]]
    save_skills(rejected, out / ("rejected.jsonl" if a.bisect else "rejected_for_layer3.jsonl"))
    write_summary(out / "summary.md", noise, rows, final_lib, candidates, evaluator, trace,
                  l3_batches, noise_note)
    print((out / "summary.md").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
