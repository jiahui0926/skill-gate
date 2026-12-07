"""Skill text <-> (condition, steps) (spec §5.2), and trajectory formatting for extraction."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_WHEN = re.compile(r"\bwhen\s*:", re.I)
_STEPS = re.compile(r"\bsteps\s*:", re.I)
_MARK = re.compile(r"(?:^|(?<=\s))(\d+)[.)]\s+")


@dataclass
class Parsed:
    condition: str
    steps: list[str] = field(default_factory=list)
    canonical: bool = False      # "When:" and "Steps:" present, condition and >= 1 step found
    fallback: bool = False       # first-colon fallback was used

    @property
    def text(self) -> str:
        return render_skill(self.condition, self.steps)


def split_steps(block: str) -> list[str]:
    """Split a numbered list. Only markers numbered 1, 2, 3, ... in sequence count, so
    "heat it with microwave 1. 2. Go to ..." splits into two steps, not three."""
    block = block.strip()
    starts, expected = [], 1
    for m in _MARK.finditer(block):
        if int(m.group(1)) == expected:
            starts.append((m.start(), m.end()))
            expected += 1
    if not starts:
        return [l.strip(" -*") for l in block.splitlines() if l.strip(" -*")]
    out = []
    for i, (_, body_start) in enumerate(starts):
        end = starts[i + 1][0] if i + 1 < len(starts) else len(block)
        step = " ".join(block[body_start:end].split())
        if step:
            out.append(step)
    return out


def _clean(text: str) -> str:
    t = text.strip()
    t = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", t)          # code fences
    return t.replace("**", "").strip()


def parse_skill(text: str) -> Parsed:
    t = _clean(text)
    w, s = _WHEN.search(t), _STEPS.search(t)
    if w and s and w.end() <= s.start():
        cond = " ".join(t[w.end():s.start()].split())
        steps = split_steps(t[s.end():])
        if cond and steps:
            return Parsed(cond, steps, canonical=True)
    # Fallback (spec §5.2): condition = text before the first ':', steps = text after it.
    i = t.find(":")
    if i < 0:
        return Parsed(" ".join(t.split()), [], canonical=False, fallback=True)
    return Parsed(" ".join(t[:i].split()), split_steps(t[i + 1:]), canonical=False, fallback=True)


def render_skill(condition: str, steps: list[str]) -> str:
    """Canonical format: 'When: <condition>\\nSteps:\\n1. ...\\n2. ...'."""
    return "When: " + condition.strip() + "\nSteps:\n" + "\n".join(
        f"{i}. {s.strip()}" for i, s in enumerate(steps, 1))


def steps_block(steps: list[str]) -> str:
    return "\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1))


def norm(s: str) -> str:
    return " ".join(s.lower().split()).rstrip(".")


def format_trajectory(transcript: dict) -> str:
    """ReAct-style text of one episode: initial observation, then '> action' / observation."""
    lines = [transcript["messages"][1]["content"].strip()]
    for t in transcript["transcript"]:
        lines.append(f"> {t['action']}")
        lines.append(t["observation"].strip())
    return "\n".join(lines)
