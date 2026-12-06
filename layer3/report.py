"""Stage C report: compare admission strategies run by layer2.run_layer2 (validation phase).

    python -m layer3.report --candidates data/skills/candidates.jsonl \\
        --run S2=results/stageC_S2 --run S3=results/stageC_S3 --out results/stageC_report.md

Validation cost counts distinct library runs on val_48 needed by each strategy's decisions
(each paired test adds one library run; its reference is the empty-library run or an
earlier test's library, which is already run). The A/A repeat used for k is listed separately.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HARMFUL = ("wrong_step", "over_general")


def load_run(d: Path) -> dict:
    rows = [json.loads(l) for l in open(d / "decisions.jsonl")]
    trace = [json.loads(l) for l in open(d / "layer3_trace.jsonl")] if (d / "layer3_trace.jsonl").exists() else []
    l3 = [json.loads(l) for l in open(d / "layer3_batches.jsonl")] if (d / "layer3_batches.jsonl").exists() else []
    final = [json.loads(l)["id"] for l in open(d / "final_library.jsonl")]
    noise = json.loads((d / "noise.json").read_text())
    return {"rows": rows, "trace": trace, "l3": l3, "final": final, "noise": noise}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--run", action="append", required=True, help="NAME=DIR")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    cands = {json.loads(l)["skill_id"]: json.loads(l) for l in open(a.candidates) if l.strip()}
    kind = {k: c["kind"] for k, c in cands.items()}
    harmful = [k for k, v in kind.items() if v in HARMFUL]
    runs = {n: load_run(Path(d)) for n, d in (r.split("=", 1) for r in a.run)}

    L = ["# Stage C: admission strategies on val_48 (validation phase)", ""]
    any_run = next(iter(runs.values()))
    L.append(f"k = {any_run['noise']['threshold']} (rule {any_run['noise'].get('rule')}, "
             f"f = {any_run['noise'].get('f_total_flips_runs_0_1')}). Rule: accept iff repaired >= regressed "
             f"and regressed <= k.")
    L += ["", "| strategy | final library | harmful admitted | good rejected | paired tests | "
              "val library runs (episodes) |", "|---|---|---|---|---|---|"]
    for n, r in runs.items():
        fin = set(r["final"])
        h_in = [h for h in harmful if h in fin]
        good_out = [k for k in cands if kind[k] not in HARMFUL and k not in fin]
        tests = len(r["rows"]) + len(r["trace"])
        L.append(f"| {n} | {len(fin)} | {len(h_in)}/6 {h_in or ''} | {len(good_out)} {good_out or ''} | "
                 f"{tests} | {tests + 1} ({48 * (tests + 1)}) |")
    L += ["", "Val library runs = 1 (empty library, also A/A run 0) + one per paired test. "
              "The A/A repeat (48 episodes) is shared by all strategies.", ""]

    L += ["## Layer 2 decisions per batch", "", "| strategy | batch | size | repaired | regressed | net | "
          "base SR → new SR | decision | admitted |", "|---|---|---|---|---|---|---|---|---|"]
    for n, r in runs.items():
        for row in r["rows"]:
            p = row["paired"]
            L.append(f"| {n} | B{row['batch_index'] + 1} | {len(row['batch_ids'])} | {p['n_fixed']} | {p['n_broken']} | "
                     f"{p['n_fixed'] - p['n_broken']:+d} | {p['base_success_rate']:.3f} → {p['new_success_rate']:.3f} | "
                     f"{'ADMIT' if row['admit'] else 'REJECT'} | {len(row['admitted_ids'])} |")
    L.append("")

    for n, r in runs.items():
        if not r["l3"]:
            continue
        rej = [row for row in r["rows"] if not row["admit"]]
        L += [f"## Layer 3 diagnostics ({n})", "", "| batch | size | subsets tested | max depth | culprits | "
              "harmful among culprits | interaction | admitted |", "|---|---|---|---|---|---|---|---|"]
        for b in r["l3"]:
            bi = rej[b["rejected_batch_no"]]["batch_index"]
            cul = b["culprits"]
            L.append(f"| B{bi + 1} | {len(b['batch_ids'])} | {b['subsets_tested']} | {b['max_depth']} | "
                     f"{', '.join(cul) or '-'} | {sum(kind[c] in HARMFUL for c in cul)}/{len(cul)} | "
                     f"{'yes' if b['interaction'] else 'no'} | {len(b['admitted_ids'])} |")
        L += ["", "Sub-tests:", "", "| batch | path | skills | repaired | regressed | decision |", "|---|---|---|---|---|---|"]
        for t in r["trace"]:
            bi = rej[t["rejected_batch_no"]]["batch_index"]
            L.append(f"| B{bi + 1} | {t['path']} | {', '.join(t['skill_ids'])} | {t['n_fixed']} | {t['n_broken']} | "
                     f"{'ACCEPT' if t['admit'] else 'REJECT'} |")
        L.append("")

    L += ["## Which layer removed each harmful variant", "", "| variant | kind | " + " | ".join(runs) + " |",
          "|---|---|" + "---|" * len(runs)]
    for h in harmful:
        cells = []
        for n, r in runs.items():
            if h in set(r["final"]):
                cells.append("admitted")
                continue
            row = next(x for x in r["rows"] if h in x["batch_ids"])
            in_l3 = any(h in b["culprits"] for b in r["l3"])
            cells.append("Layer 3 (culprit)" if in_l3 else ("Layer 3 (fallback)" if r["l3"] and not row["admit"]
                                                              else "Layer 2 (batch rejected)"))
        L.append(f"| {h} | {kind[h]} | " + " | ".join(cells) + " |")
    Path(a.out).write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
