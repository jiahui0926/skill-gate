"""Skill objects, library identity, and JSONL I/O.

A skill file is JSONL, one skill per line:
    {"id": "heat_01", "text": "When: ... Steps: 1. ... 2. ...",
     "kind": "natural" | "paraphrase" | "harmful", "task_type": "heat", "batch": 0}

Only "id" and "text" are required. "kind" and "task_type" are used for
analysis only (e.g. checking whether Layer 2 caught the 6 controlled harmful
variants); the gate itself never looks at them.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

# Known-harmful kinds: "harmful" in the example file, "wrong_step" / "over_general"
# in the spec's candidates.jsonl. Used for analysis and the fake agent only.
HARMFUL_KINDS = frozenset({"harmful", "wrong_step", "over_general"})


@dataclass(frozen=True)
class Skill:
    id: str
    text: str
    kind: str = "natural"
    task_type: str | None = None
    batch: int | None = None
    meta: tuple = field(default_factory=tuple)  # frozen-friendly extra info

    def to_dict(self) -> dict:
        d = {"id": self.id, "text": self.text, "kind": self.kind}
        if self.task_type is not None:
            d["task_type"] = self.task_type
        if self.batch is not None:
            d["batch"] = self.batch
        return d


def library_key(skills: Sequence[Skill], salt: str = "") -> str:
    """Identity of a library *as it appears in the prompt*.

    Order matters because the skills are appended to the system prompt in
    order, so [a, b] and [b, a] are different prompts and get different keys.
    `salt` (the runner's signature: model, prompt version, decoding settings)
    keeps runs with different agent settings apart in a shared cache.
    """
    h = hashlib.sha1()
    for s in skills:
        h.update(s.text.strip().encode("utf-8"))
        h.update(b"\x1e")
    if salt:
        h.update(b"\x1d" + salt.encode("utf-8"))
    return h.hexdigest()[:16]


def load_skills(path: str | Path) -> list[Skill]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            out.append(
                Skill(
                    id=str(d["id"]),
                    text=d["text"],
                    kind=d.get("kind", "natural"),
                    task_type=d.get("task_type"),
                    batch=d.get("batch"),
                )
            )
    return out


def save_skills(skills: Iterable[Skill], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for s in skills:
            f.write(json.dumps(s.to_dict(), ensure_ascii=False) + "\n")


def group_batches(skills: Sequence[Skill]) -> list[list[Skill]]:
    """Group candidates by their "batch" field, in ascending batch order."""
    groups: dict[int, list[Skill]] = {}
    for s in skills:
        if s.batch is None:
            raise ValueError(f"skill {s.id} has no 'batch' field")
        groups.setdefault(int(s.batch), []).append(s)
    return [groups[k] for k in sorted(groups)]


def format_library(skills: Sequence[Skill]) -> str:
    """How the library is rendered into the agent's system prompt (spec §4.4):
    numbered in library order; never exposes ids, kinds or provenance."""
    if not skills:
        return ""
    lines = ["## Skills",
             "The following skills may help. Use a skill only when its condition applies "
             "to the current task."]
    for i, s in enumerate(skills, 1):
        lines += ["", f"### Skill {i}", s.text.strip()]
    return "\n".join(lines)
