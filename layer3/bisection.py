"""Layer 3: bisection, run only when Layer 2 rejects a whole batch.

Split the rejected batch into two halves and test each half with the same
paired test as Layer 2. A half that passes is admitted; a half that fails is
split again, until single skills are left. A single skill that fails is
rejected. So only the one or two harmful skills are rejected, not the batch.

Order: the left half is tested against the current library; if it is
admitted, the right half is tested against "library + left half". This keeps
every admitted piece tested against the library it will actually live in, and
the "library + left" baseline is already cached, so it costs nothing extra.

Cost: every test is one run of the 48 tasks (the baseline is cached). For a
batch of n skills with one harmful skill, about 2*log2(n) tests.
"""
from __future__ import annotations

import logging
from typing import Sequence

from layer2.paired_test import AdmissionGate, Decision
from layer2.skills import Skill

log = logging.getLogger("layer3")


class Bisector:
    """Use as the `on_reject` hook of `AdmissionGate.run_stream`."""

    def __init__(self, max_tests_per_batch: int | None = None):
        # Safety limit on tests per rejected batch; when hit, the groups not yet
        # resolved are rejected as a whole (the safe choice). None = no limit.
        self.max_tests = max_tests_per_batch
        self.trace: list[dict] = []          # every sub-test, for decisions.jsonl / summary
        self._batch_no = -1

    def __call__(self, gate: AdmissionGate, library: list[Skill], batch: list[Skill],
                 decision: Decision) -> list[Skill]:
        self._batch_no += 1
        self._lib = list(library)
        self._admitted: list[Skill] = []
        self._rejected: list[Skill] = []
        self._tests = 0
        if len(batch) == 1:                  # a single skill already failed in Layer 2
            self._rejected = list(batch)
        else:
            self._split(gate, batch, path="")
        log.info("bisection: admitted %s, rejected %s (%d tests)",
                 [s.id for s in self._admitted], [s.id for s in self._rejected], self._tests)
        return self._admitted

    def _split(self, gate: AdmissionGate, group: Sequence[Skill], path: str) -> None:
        """`group` is known to fail against the current library; find what to keep."""
        mid = (len(group) + 1) // 2
        for half, tag in ((list(group[:mid]), "L"), (list(group[mid:]), "R")):
            if not half:
                continue
            if self.max_tests is not None and self._tests >= self.max_tests:
                log.warning("test limit reached; rejecting %s unresolved", [s.id for s in half])
                self._rejected += half
                continue
            d = gate.test(self._lib, half)
            self._tests += 1
            self.trace.append({
                "rejected_batch_no": self._batch_no, "path": path + tag, "layer": 3,
                "skill_ids": [s.id for s in half], "library_size": len(self._lib),
                "admit": d.admit, "reason": d.reason,
                "n_fixed": d.paired.n_fixed, "n_broken": d.paired.n_broken,
                "fixed": d.paired.fixed, "broken": d.paired.broken,
                "base_success_rate": d.paired.base_success_rate,
                "new_success_rate": d.paired.new_success_rate,
            })
            if d.admit:
                self._lib += half
                self._admitted += half
            elif len(half) == 1:
                self._rejected += half       # found a harmful skill
            else:
                self._split(gate, half, path + tag)
