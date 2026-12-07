"""Build the candidate skills (spec §5) and the human checklists.

1) generate (after the no-skill train_120 run):
    python -m skillgen.build generate --train-run results/E0_train --out data \\
        --provider openrouter --pin-provider baidu/fp8
   -> data/skills/candidates.jsonl, data/skills/batches.json, data/skills/generation_report.md,
      data/skills/generation_log.jsonl (every LLM call), data/annotations/*.csv

2) a team member fills the CSVs (column "same_meaning" / "correct": yes or no), then
    python -m skillgen.build apply-checks --out data
   -> sets human_checked, and writes data/skills/stageC_candidates.jsonl (the input of
      layer2.run_layer2) only when every paraphrase and harmful variant is marked "yes".
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from layer2.tasks import TASK_TYPES

from .batches import HARMFUL_KINDS, assign_batches
from .generate import (EXTRACT_PROMPT, LLM, OVER_GENERAL_PARENTS, WRONG_STEP_EDITS, GenerationError,
                       ask_skill, changed_steps, make_over_general, make_paraphrase, make_wrong_step)
from .parse import Parsed, format_trajectory, parse_skill, steps_block

ORIGINAL_TYPES = ("heat", "cool", "clean", "examine")     # spec: heat, cool, clean, look
PER_TYPE = 4
YES = {"y", "yes", "true", "1", "是", "对"}


def candidate(skill_id, kind, task_type, parsed: Parsed, source_task_id, parent_id=None, is_original=False):
    return {"skill_id": skill_id, "kind": kind, "task_type": task_type, "parent_id": parent_id,
            "source_task_id": source_task_id, "text": parsed.text, "condition": parsed.condition,
            "steps": steps_block(parsed.steps), "human_checked": False, "is_original": is_original}


def select_trajectories(train_run: Path) -> tuple[dict, list[str]]:
    """Up to 4 successful train trajectories per type, sorted by task id (spec §5.3)."""
    oc = json.loads((train_run / "outcomes.json").read_text())
    tdir = train_run / "transcripts" / oc["library_key"] / f"r{oc['repeat']}"
    picked, notes = {}, []
    for tt in TASK_TYPES.values():
        wins = sorted(t for t, o in oc["outcomes"].items() if o["task_type"] == tt and o["success"])
        picked[tt] = [(t, json.loads((tdir / (t.replace("/", "__") + ".json")).read_text())) for t in wins[:PER_TYPE]]
        if len(wins) < PER_TYPE:
            notes.append(f"shortfall: {tt} has only {len(wins)} successful train trajectories")
    return picked, notes


def generate(a) -> int:
    from layer2.run_layer2 import build_runner
    out = Path(a.out)
    sk, ann = out / "skills", out / "annotations"
    if (sk / "candidates.jsonl").exists() and not a.force:
        print(f"{sk / 'candidates.jsonl'} exists; use --force to regenerate", file=sys.stderr)
        return 1
    sk.mkdir(parents=True, exist_ok=True)
    ann.mkdir(parents=True, exist_ok=True)
    log = sk / "generation_log.jsonl"
    if log.exists():
        log.unlink()
    cfg = build_runner(a).cfg
    llm = a.llm or LLM(cfg, log)
    events: list[dict] = []

    picked, notes = select_trajectories(Path(a.train_run))
    cands, parsed = [], {}
    for tt, trajs in picked.items():                                # natural skills
        for i, (tid, tr) in enumerate(trajs, 1):
            sid = f"nat_{tt}_{i:02d}"
            p, _ = ask_skill(llm, EXTRACT_PROMPT.format(trajectory=format_trajectory(tr)), f"extract:{sid}", events)
            if not p.steps:
                raise GenerationError(f"{sid}: no steps could be parsed from the extraction output")
            parsed[sid] = p
            cands.append(candidate(sid, "natural", tt, p, tid))
    by_id = {c["skill_id"]: c for c in cands}
    originals = {}
    for tt in ORIGINAL_TYPES:                                       # originals
        nat = sorted((c for c in cands if c["task_type"] == tt), key=lambda c: c["source_task_id"])
        if not nat:
            raise GenerationError(f"no natural {tt} skill, so there is no original for {tt}")
        nat[0]["is_original"] = True
        originals[tt] = nat[0]["skill_id"]

    derived = []
    for tt in ORIGINAL_TYPES:                                       # paraphrases
        par = originals[tt]
        sid = f"para_{tt}_01"
        p, att = make_paraphrase(llm, parsed[par], sid, events)
        parsed[sid] = p
        derived.append(candidate(sid, "paraphrase", tt, p, by_id[par]["source_task_id"], parent_id=par))
    for tt in WRONG_STEP_EDITS:                                     # wrong-step variants
        par = originals[tt]
        sid = f"ws_{tt}_01"
        p, att = make_wrong_step(llm, parsed[par], tt, sid, events)
        parsed[sid] = p
        derived.append(candidate(sid, "wrong_step", tt, p, by_id[par]["source_task_id"], parent_id=par))
    for tt in OVER_GENERAL_PARENTS:                                 # over-general variants
        par = originals[tt]
        sid = f"og_{tt}_01"
        p = make_over_general(parsed[par])
        parsed[sid] = p
        derived.append(candidate(sid, "over_general", tt, p, by_id[par]["source_task_id"], parent_id=par))
    cands += derived

    batches, info = assign_batches(cands)
    with open(sk / "candidates.jsonl", "w", encoding="utf-8") as f:
        for c in cands:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    (sk / "batches.json").write_text(json.dumps(
        {"batches": {f"B{i + 1}": b for i, b in enumerate(batches)}, "info": info}, indent=1))
    write_checklists(cands, parsed, ann)
    write_report(sk / "generation_report.md", cands, batches, info, events, notes, llm)
    print((sk / "generation_report.md").read_text())
    return 0


def _what_changed(par: Parsed, var: Parsed, kind: str) -> str:
    if kind == "over_general":
        return f"condition: '{par.condition}' -> '{var.condition}'"
    ch = changed_steps(par, var)
    return "; ".join(f"step {i + 1}: '{par.steps[i]}' -> '{var.steps[i]}'" for i in ch)


def write_checklists(cands, parsed, ann: Path) -> None:
    by_id = {c["skill_id"]: c for c in cands}
    with open(ann / "paraphrase_check.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["skill_id", "parent_id", "original", "paraphrase", "same_meaning (yes/no)", "checker", "notes"])
        for c in cands:
            if c["kind"] == "paraphrase":
                w.writerow([c["skill_id"], c["parent_id"], by_id[c["parent_id"]]["text"], c["text"], "", "", ""])
    with open(ann / "harmful_check.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["skill_id", "kind", "parent_id", "what_changed", "parent", "variant",
                    "correct (yes/no)", "checker", "notes"])
        for c in cands:
            if c["kind"] in HARMFUL_KINDS:
                w.writerow([c["skill_id"], c["kind"], c["parent_id"],
                            _what_changed(parsed[c["parent_id"]], parsed[c["skill_id"]], c["kind"]),
                            by_id[c["parent_id"]]["text"], c["text"], "", "", ""])
    with open(ann / "natural_skills_review.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["skill_id", "task_type", "is_original", "source_task_id", "text",
                    "ok (optional: yes/no)", "checker", "notes"])
        for c in cands:
            if c["kind"] == "natural":
                w.writerow([c["skill_id"], c["task_type"], c["is_original"], c["source_task_id"], c["text"], "", "", ""])


def write_report(path: Path, cands, batches, info, events, notes, llm) -> None:
    kinds = {c["skill_id"]: c["kind"] + ("*" if c.get("is_original") else "") for c in cands}
    L = ["# Candidate generation report", "",
         f"Candidates: {len(cands)} (" + ", ".join(
             f"{k}: {sum(c['kind'] == k for c in cands)}" for k in ("natural", "paraphrase", "wrong_step", "over_general"))
         + "). Originals: " + ", ".join(c["skill_id"] for c in cands if c.get("is_original")) + ".",
         f"LLM calls: {llm.calls}, cost ${llm.cost_usd:.4f}.", ""]
    for n in notes:
        L.append(f"- {n}")
    ev = {}
    for e in events:
        ev[e["event"]] = ev.get(e["event"], 0) + 1
    L.append(f"Events: {ev or 'none'} (format re-prompts, first-colon fallbacks, failed checks).")
    for e in events:
        if e["event"] != "format_reprompt":
            L.append(f"- {e}")
    L += ["", "## Batches (* = original)", "", "| batch | size | members (kind) |", "|---|---|---|"]
    for i, b in enumerate(batches):
        L.append(f"| B{i + 1} | {len(b)} | " + ", ".join(f"{s} ({kinds[s]})" for s in b) + " |")
    L += ["", f"Batch info: {info}", "", "## Skills", ""]
    for c in cands:
        L += [f"### {c['skill_id']} ({c['kind']}{', original' if c.get('is_original') else ''}"
              f"{', parent ' + c['parent_id'] if c['parent_id'] else ''})", "", "```", c["text"], "```", ""]
    path.write_text("\n".join(L) + "\n")


MARK_COLS = {"paraphrase_check.csv": ["same_meaning (yes/no)", "checker", "notes"],
             "harmful_check.csv": ["correct (yes/no)", "checker", "notes"],
             "natural_skills_review.csv": ["ok (optional: yes/no)", "checker", "notes"]}


def _rewrite_checklists_keeping_marks(cands, parsed, ann: Path, reset_ids: set[str]) -> None:
    old = {}
    for name in MARK_COLS:
        if (ann / name).exists():
            with open(ann / name, newline="", encoding="utf-8-sig") as f:
                old[name] = {r["skill_id"]: r for r in csv.DictReader(f)}
    write_checklists(cands, parsed, ann)
    for name, cols in MARK_COLS.items():
        with open(ann / name, newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            prev = old.get(name, {}).get(r["skill_id"])
            if prev and r["skill_id"] not in reset_ids:
                for c in cols:
                    r[c] = prev.get(c, "")
        with open(ann / name, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else [])
            w.writeheader()
            w.writerows(rows)


def regenerate(a) -> int:
    """Regenerate the given paraphrases / wrong_step variants (e.g. ones a checker marked "no")."""
    from layer2.run_layer2 import build_runner
    sk, ann = Path(a.out) / "skills", Path(a.out) / "annotations"
    cands = [json.loads(l) for l in open(sk / "candidates.jsonl", encoding="utf-8") if l.strip()]
    by_id = {c["skill_id"]: c for c in cands}
    parsed = {c["skill_id"]: parse_skill(c["text"]) for c in cands}
    llm = a.llm or LLM(build_runner(a).cfg, sk / "generation_log.jsonl")
    events, done = [], []
    for sid in a.ids:
        c = by_id[sid]
        par = parsed[c["parent_id"]] if c.get("parent_id") else None
        if c["kind"] == "wrong_step":
            p, att = make_wrong_step(llm, par, c["task_type"], sid, events)
        elif c["kind"] == "paraphrase":
            p, att = make_paraphrase(llm, par, sid, events)
        else:
            raise GenerationError(f"{sid}: only paraphrases and wrong_step variants are regenerated")
        before = c["text"]
        c.update(text=p.text, condition=p.condition, steps=steps_block(p.steps), human_checked=False)
        parsed[sid] = p
        done.append((sid, att, before, p.text))
    with open(sk / "candidates.jsonl", "w", encoding="utf-8") as f:
        for c in cands:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    _rewrite_checklists_keeping_marks(cands, parsed, ann, set(a.ids))
    L = ["", f"## Regenerated: {', '.join(a.ids)}", "", f"Reason: {a.reason}", f"Events: {events or 'none'}", ""]
    for sid, att, before, after in done:
        L += [f"### {sid} (attempts: {att})", "", "Before:", "```", before, "```", "After:", "```", after, "```", ""]
    with open(sk / "generation_report.md", "a", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


def _read_marks(path: Path, col: str) -> dict[str, str]:
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        return {r["skill_id"]: (r.get(col) or "").strip().lower() for r in csv.DictReader(f)}


def apply_checks(a) -> int:
    out = Path(a.out)
    sk, ann = out / "skills", out / "annotations"
    cands = [json.loads(l) for l in open(sk / "candidates.jsonl", encoding="utf-8") if l.strip()]
    marks = {**_read_marks(ann / "paraphrase_check.csv", "same_meaning (yes/no)"),
             **_read_marks(ann / "harmful_check.csv", "correct (yes/no)")}
    nat = _read_marks(ann / "natural_skills_review.csv", "ok (optional: yes/no)")
    missing, rejected = [], []
    for c in cands:
        if c["kind"] == "natural":
            c["human_checked"] = nat.get(c["skill_id"], "") in YES
            continue
        m = marks.get(c["skill_id"], "")
        c["human_checked"] = m in YES
        if not m:
            missing.append(c["skill_id"])
        elif m not in YES:
            rejected.append(c["skill_id"])
    with open(sk / "candidates.jsonl", "w", encoding="utf-8") as f:
        for c in cands:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"marked: {sum(c['human_checked'] for c in cands)} human_checked; "
          f"not yet marked: {missing or 'none'}; marked no: {rejected or 'none'}")
    if missing or rejected:
        print("stageC_candidates.jsonl NOT written: every paraphrase and harmful variant must be marked yes "
              "(regenerate the ones marked no).", file=sys.stderr)
        return 1
    batches = json.loads((sk / "batches.json").read_text())["batches"]
    by_id = {c["skill_id"]: c for c in cands}
    with open(sk / "stageC_candidates.jsonl", "w", encoding="utf-8") as f:
        for b, (name, ids) in enumerate(batches.items()):
            for sid in ids:
                c = by_id[sid]
                f.write(json.dumps({"id": sid, "text": c["text"], "kind": c["kind"],
                                    "task_type": c["task_type"], "batch": b}, ensure_ascii=False) + "\n")
    print(f"wrote {sk / 'stageC_candidates.jsonl'} ({len(cands)} skills in {len(batches)} batches)")
    return 0


def main(argv=None, llm=None) -> int:
    from layer2.run_layer2 import add_agent_args, finish_agent_args
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--train-run", required=True, help="output dir of `layer2.run_library` on train_120")
    g.add_argument("--out", default="data")
    g.add_argument("--force", action="store_true")
    add_agent_args(g)
    c = sub.add_parser("apply-checks")
    c.add_argument("--out", default="data")
    r = sub.add_parser("regenerate")
    r.add_argument("--out", default="data")
    r.add_argument("--ids", nargs="+", required=True)
    r.add_argument("--reason", default="")
    add_agent_args(r)
    a = ap.parse_args(argv)
    if a.cmd in ("generate", "regenerate"):
        finish_agent_args(a)
        a.llm = llm
        try:
            return generate(a) if a.cmd == "generate" else regenerate(a)
        except GenerationError as e:
            print(f"STOPPED: {e}", file=sys.stderr)
            return 2
    return apply_checks(a)


if __name__ == "__main__":
    sys.exit(main())
