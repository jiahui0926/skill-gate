"""Run one library on one task set (E0 train/test runs, final test evaluations).

    python -m layer2.run_library --tasks splits/train_120.json --out results/E0_train \\
        --cache results/episodes.jsonl --provider openrouter --pin-provider baidu/fp8 --workers 12

Writes <out>/summary.md and <out>/outcomes.json (task_id -> success, turns, type). Episodes go
through the same cache as every other run, so nothing is run twice.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

from .budget import BudgetExceeded, episode_cost
from .run_layer2 import add_agent_args, finish_agent_args, make_evaluator
from .skills import load_skills
from .tasks import load_tasks


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--library", help="JSONL of skills (default: empty library)")
    ap.add_argument("--repeat", type=int, default=0)
    ap.add_argument("--out", required=True)
    add_agent_args(ap)
    a = ap.parse_args(argv)
    finish_agent_args(a)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(out / "run.log")])
    tasks = load_tasks(a.tasks)
    library = load_skills(a.library) if a.library else []
    ev = make_evaluator(a, tasks, out)
    try:
        res = ev.outcomes(library, repeat=a.repeat)
    except BudgetExceeded as e:
        msg = (f"STOPPED: {e}. Episodes run: {ev.episodes_run}, cumulative spent: ${ev.spent_usd:.2f}. "
               f"Rerun the same command to resume.")
        logging.error(msg)
        print(msg, file=sys.stderr)
        return 2

    rs = list(res.values())
    types = sorted({t.task_type for t in tasks})
    L = [f"# Library run: {len(library)} skills on {a.tasks} (repeat {a.repeat})", "",
         f"Episodes: {len(rs)}/{len(tasks)} (missing = infrastructure failures: {len(tasks) - len(rs)}).",
         f"Success rate: **{np.mean([r.success for r in rs]):.3f}**; avg turns {np.mean([r.steps for r in rs]):.1f}; "
         f"cost ${sum(episode_cost(r.extra, ev.price_in, ev.price_out, ev.price_cache) for r in rs):.3f}.", "",
         "| type | n | success |", "|---|---|---|"]
    for t in types:
        sub = [r for r in rs if r.task_type == t]
        L.append(f"| {t} | {len(sub)} | {sum(r.success for r in sub)}/{len(sub)} |")
    (out / "summary.md").write_text("\n".join(L) + "\n")
    (out / "outcomes.json").write_text(json.dumps(
        {"library_key": ev.key(library), "repeat": a.repeat, "skill_ids": [s.id for s in library],
         "outcomes": {r.task_id: {"success": r.success, "turns": r.steps, "task_type": r.task_type}
                      for r in rs}}, indent=1))
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
