"""Validation-task selection for the admission test (valid_seen, 8 per type).

ALFWorld game files live at
    $ALFWORLD_DATA/json_2.1.1/<split>/<task_dir>/<trial_dir>/game.tw-pddl
and the task type is the prefix of <task_dir>.
"""
from __future__ import annotations

import json
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path

# ALFWorld's six task types (directory prefix -> short name used in the paper).
TASK_TYPES = {
    "pick_and_place_simple": "pick",
    "look_at_obj_in_light": "examine",
    "pick_clean_then_place_in_recep": "clean",
    "pick_heat_then_place_in_recep": "heat",
    "pick_cool_then_place_in_recep": "cool",
    "pick_two_obj_and_place": "pick_two",
}


@dataclass(frozen=True)
class Task:
    task_id: str      # "<task_dir>/<trial_dir>", unique within a split
    gamefile: str     # absolute path to game.tw-pddl
    task_type: str    # one of TASK_TYPES.values()


def task_type_of(task_dir: str) -> str | None:
    for prefix, short in TASK_TYPES.items():
        if task_dir.startswith(prefix):
            return short
    return None


def discover(split: str = "valid_seen", data_root: str | None = None) -> list[Task]:
    root = Path(data_root or os.environ.get("ALFWORLD_DATA", "~/.cache/alfworld")).expanduser()
    split_dir = root / "json_2.1.1" / split
    if not split_dir.is_dir():
        raise FileNotFoundError(
            f"{split_dir} not found. Run `alfworld-download` and/or set ALFWORLD_DATA."
        )
    tasks = []
    for gamefile in sorted(split_dir.glob("*/*/game.tw-pddl")):
        trial_dir = gamefile.parent
        task_dir = trial_dir.parent
        ttype = task_type_of(task_dir.name)
        if ttype is None:
            continue  # e.g. pick_and_place_with_movable_recep is not in ALFWorld's 6 types
        tasks.append(Task(f"{task_dir.name}/{trial_dir.name}", str(gamefile), ttype))
    return tasks


def stratified_sample(tasks: list[Task], per_type: int = 8, seed: int = 0) -> list[Task]:
    rng = random.Random(seed)
    by_type: dict[str, list[Task]] = {}
    for t in tasks:
        by_type.setdefault(t.task_type, []).append(t)
    out = []
    for ttype in TASK_TYPES.values():
        pool = sorted(by_type.get(ttype, []), key=lambda t: t.task_id)
        if len(pool) < per_type:
            raise ValueError(f"only {len(pool)} {ttype} tasks, need {per_type}")
        out.extend(rng.sample(pool, per_type))
    return out


def save_tasks(tasks: list[Task], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump([asdict(t) for t in tasks], f, indent=1)


def load_tasks(path: str | Path) -> list[Task]:
    with open(path, encoding="utf-8") as f:
        return [Task(**d) for d in json.load(f)]


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Pick the 48 valid_seen admission tasks (8 per type).")
    ap.add_argument("--split", default="valid_seen")
    ap.add_argument("--per-type", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--out", default="splits/valid_seen_48.json")
    a = ap.parse_args()
    ts = stratified_sample(discover(a.split, a.data_root), a.per_type, a.seed)
    save_tasks(ts, a.out)
    print(f"wrote {len(ts)} tasks to {a.out}")
