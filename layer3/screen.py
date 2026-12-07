"""Layer 3 as written in the implementation spec (§7.3): `screen_batch`.

Differences from the sequential `Bisector` in bisection.py:

* Every paired test is relative to the SAME reference library `L_ref` (the
  library before this round). The right half is not tested on top of the
  admitted left half.
* Split point is `mid = len(S) // 2` (for 9 skills: 4 + 5).
* After the recursion, the union of the accepted nodes is tested once more
  (combined check). If that fails, an "interaction" event is logged and the
  accepted nodes are merged greedily, largest first.
* Subsets are kept in batch order and identified by their skill ids, so a
  subset is never tested twice (and the episode cache makes repeats free anyway).

The accept rule is the gate's rule: `repaired >= regressed and regressed <= k`,
with k = gate.noise_threshold.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Sequence

from layer2.paired_test import Decision
from layer2.skills import Skill

log = logging.getLogger("layer3")


@dataclass
class ScreenResult:
    admitted: list[Skill]
    tests: list[dict]             # one row per distinct subset, in the order tested (root first)
    interaction: dict | None      # set when the combined check rejected the recursion's result
    culprits: list[str]           # single skills rejected by the recursion
    max_depth: int

    @property
    def n_subsets_tested(self) -> int:
        return len(self.tests)


def _net(d: Decision) -> int:
    return d.paired.n_fixed - d.paired.n_broken


def screen_batch(gate, library: Sequence[Skill], batch: Sequence[Skill],
                 root_decision: Decision | None = None) -> ScreenResult:
    """Return the subset of `batch` to admit on top of `library` (= L_ref).

    `gate` needs `test(library, subset) -> Decision` (layer2.AdmissionGate).
    `root_decision` is the Layer 2 result for the whole batch; when given, the
    root is not tested again.
    """
    L_ref = list(library)
    B = list(batch)
    ids = [s.id for s in B]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate skill ids in batch: {ids}")
    pos = {s.id: i for i, s in enumerate(B)}
    evaluator = getattr(gate, "evaluator", None)

    tested: dict[tuple[str, ...], Decision] = {}
    rows: list[dict] = []
    maximal: list[list[Skill]] = []
    culprits: list[str] = []

    def test(S: list[Skill], phase: str, depth: int | None, path: str) -> Decision:
        key = tuple(s.id for s in S)
        if key in tested:
            return tested[key]
        if phase == "root" and root_decision is not None and list(root_decision.batch_ids) == ids:
            d, new_eps, source = root_decision, 0, "layer2"
        else:
            before = evaluator.episodes_run if evaluator is not None else 0
            d = gate.test(L_ref, S)
            new_eps = (evaluator.episodes_run - before) if evaluator is not None else 0
            source = "layer3"
        tested[key] = d
        p = d.paired
        rows.append({
            "phase": phase, "depth": depth, "path": path or "root", "source": source,
            "skill_ids": list(key), "library_size": len(L_ref),
            "admit": d.admit, "reason": d.reason,
            "n": p.n, "n_fixed": p.n_fixed, "n_broken": p.n_broken, "net": _net(d),
            "both_success": p.both_success, "both_fail": p.both_fail,
            "fixed": list(p.fixed), "broken": list(p.broken),
            "base_success_rate": p.base_success_rate, "new_success_rate": p.new_success_rate,
            "episodes_new": new_eps,
        })
        log.info("L3 %-8s %-6s %s: repaired %d regressed %d -> %s", phase, path or "root",
                 list(key), p.n_fixed, p.n_broken, "ACCEPT" if d.admit else "REJECT")
        return d

    def bisect(S: list[Skill], depth: int, path: str) -> list[Skill]:
        d = test(S, "root" if depth == 0 else "bisect", depth, path)
        if d.admit:
            maximal.append(list(S))
            return list(S)
        if len(S) == 1:
            culprits.append(S[0].id)       # single culprit rejected
            return []
        mid = len(S) // 2
        return bisect(S[:mid], depth + 1, path + "L") + bisect(S[mid:], depth + 1, path + "R")

    admitted = bisect(B, 0, "")

    # Combined check (interactions). Skipped only if this exact set was already
    # tested and accepted. admitted can equal B even though B was rejected.
    interaction = None
    if admitted and not test(admitted, "combined", None, "combined").admit:
        interaction = {"batch_ids": ids, "bisection_result": [s.id for s in admitted],
                       "maximal_nodes": [[s.id for s in n] for n in maximal]}
        log.warning("L3 interaction: %s accepted piecewise but rejected together",
                    interaction["bisection_result"])
        # Conservative fallback: greedy merge of the maximal accepted nodes.
        nodes = sorted(maximal, key=lambda n: (-len(n), -_net(tested[tuple(s.id for s in n)]),
                                               pos[n[0].id]))
        current = nodes[0]
        for i, n in enumerate(nodes[1:], 1):
            cand = sorted(current + n, key=lambda s: pos[s.id])
            if test(cand, "merge", None, f"merge{i}").admit:
                current = cand
        admitted = current
        interaction["fallback_admitted"] = [s.id for s in admitted]

    depths = [r["depth"] for r in rows if r["depth"] is not None]
    return ScreenResult(admitted=list(admitted), tests=rows, interaction=interaction,
                        culprits=culprits, max_depth=max(depths) if depths else 0)


class SpecBisector:
    """`on_reject` hook for `AdmissionGate.run_stream` that runs `screen_batch`.

    run_stream only calls the hook for batches Layer 2 rejected; for an
    accepted batch `screen_batch` would also admit the whole batch after one
    test, so the two are equivalent.
    """

    def __init__(self):
        self.trace: list[dict] = []        # Layer 3 sub-tests only (the root is in decisions.jsonl)
        self.batches: list[dict] = []      # one diagnostics row per rejected batch
        self._batch_no = -1

    def __call__(self, gate, library: list[Skill], batch: list[Skill],
                 decision: Decision | None) -> list[Skill]:
        self._batch_no += 1
        res = screen_batch(gate, library, batch, root_decision=decision)
        for r in res.tests:
            r["rejected_batch_no"] = self._batch_no
            if r["phase"] != "root":
                self.trace.append({**r, "layer": 3})
        admitted = {s.id for s in res.admitted}
        self.batches.append({
            "rejected_batch_no": self._batch_no,
            "batch_ids": [s.id for s in batch],
            "library_size": len(library),
            "subsets_tested": res.n_subsets_tested,          # includes the Layer 2 root test
            "layer3_tests": sum(r["phase"] != "root" for r in res.tests),
            "episodes_new": sum(r["episodes_new"] for r in res.tests if r["phase"] != "root"),
            "max_depth": res.max_depth,
            "culprits": res.culprits,
            "interaction": res.interaction,
            "admitted_ids": [s.id for s in batch if s.id in admitted],
            "rejected_ids": [s.id for s in batch if s.id not in admitted],
        })
        log.info("L3 batch %d: admitted %s, rejected %s, %d subsets tested, interaction=%s",
                 self._batch_no, self.batches[-1]["admitted_ids"], self.batches[-1]["rejected_ids"],
                 res.n_subsets_tested, res.interaction is not None)
        return res.admitted
