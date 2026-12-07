"""A fake agent for testing the gate without ALFWorld or API calls.

Each task has a base success probability. A skill with a harmful kind
lowers success on its task_type; a natural skill raises it a little; any
skill adds a tiny prompt-length penalty. Outcomes are deterministic given
(library, task, repeat), and differ across repeats only by a small noise term,
mimicking temperature-0 API nondeterminism.
"""
from __future__ import annotations

import hashlib
from typing import Sequence

from .cache import EpisodeResult
from .skills import HARMFUL_KINDS, Skill, library_key
from .tasks import TASK_TYPES, Task


def _u(*parts) -> float:
    h = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(h[:8], "big") / 2 ** 64


class SimulatedRunner:
    executor = "thread"

    def __init__(self, harm: float = 0.55, help_: float = 0.08, noise: float = 0.04, seed: int = 0):
        self.harm, self.help, self.noise, self.seed = harm, help_, noise, seed

    def run(self, task: Task, skills: Sequence[Skill], repeat: int) -> EpisodeResult:
        p = 0.45 + 0.4 * _u(self.seed, "base", task.task_id)       # task difficulty
        for s in skills:
            if s.task_type == task.task_type:
                p += -self.harm if s.kind in HARMFUL_KINDS else self.help
            p -= 0.003                                               # prompt-length cost
        p = min(max(p, 0.0), 1.0)
        # Same latent draw for every library, so outcome changes are caused by p,
        # plus an independent per-(library, repeat) jitter that plays the role of API noise.
        z = _u(self.seed, "latent", task.task_id)
        if _u(self.seed, "noise", task.task_id, library_key(skills), repeat) < self.noise:
            z = _u(self.seed, "resample", task.task_id, library_key(skills), repeat)
        success = z < p
        return EpisodeResult(task.task_id, success, 12 if success else 30)


def fake_tasks(per_type: int = 8) -> list[Task]:
    return [Task(f"{full}-{i}/trial_0", f"/fake/{full}-{i}.tw-pddl", short)
            for full, short in TASK_TYPES.items() for i in range(per_type)]
