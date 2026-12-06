"""34 candidates -> 4 batches (spec §5.5), deterministic with random.Random(0).

1. The 4 originals go to B1.
2. The 4 paraphrases, shuffled, one per batch (B1..B4).
3. The 6 harmful variants, shuffled: first 3 -> B2, rest -> B4.
4. The other natural skills, shuffled, fill B1, B2, B3, B4 in that order to the sizes
   (3, 4, 8, 5 natural slots). With fewer naturals they are spread in the same
   proportions (largest remainder).
5. Order within a batch: originals first (sorted by skill_id), then the other members.

Decision for the ambiguous "then the rest in shuffle order" (recorded in NOTES.md): the
non-original members of each batch are ordered by one more random.Random(0) shuffle. Taking
them in assignment order would put the 3 harmful variants of B2/B4 next to each other at
positions 2-4, which is the cheapest possible case for bisection and would bias the cost of
Layer 3 downwards.
"""
from __future__ import annotations

import random

NATURAL_SLOTS = (3, 4, 8, 5)      # natural skills (besides the originals) per batch, spec table
HARMFUL_KINDS = ("wrong_step", "over_general")


def _shuffled(items: list[dict]) -> list[dict]:
    items = sorted(items, key=lambda c: c["skill_id"])
    random.Random(0).shuffle(items)
    return items


def _spread(n: int, slots=NATURAL_SLOTS) -> list[int]:
    total = sum(slots)
    if n >= total:
        return list(slots)
    raw = [n * s / total for s in slots]
    out = [int(x) for x in raw]
    for i in sorted(range(len(slots)), key=lambda i: -(raw[i] - out[i]))[: n - sum(out)]:
        out[i] += 1
    return out


def assign_batches(cands: list[dict]) -> tuple[list[list[str]], dict]:
    """Return (batches as lists of skill_ids in order, info)."""
    by_id = {c["skill_id"]: c for c in cands}
    originals = sorted([c for c in cands if c.get("is_original")], key=lambda c: c["skill_id"])
    paras = [c for c in cands if c["kind"] == "paraphrase"]
    harmful = [c for c in cands if c["kind"] in HARMFUL_KINDS]
    naturals = [c for c in cands if c["kind"] == "natural" and not c.get("is_original")]
    if len(originals) != 4 or len(paras) != 4 or len(harmful) != 6:
        raise ValueError(f"need 4 originals, 4 paraphrases, 6 harmful; got "
                         f"{len(originals)}, {len(paras)}, {len(harmful)}")

    members: list[list[dict]] = [[], [], [], []]
    for c in _shuffled(paras):                                  # step 2
        members[len([m for m in members if any(x['kind'] == 'paraphrase' for x in m)])].append(c)
    hs = _shuffled(harmful)                                     # step 3
    members[1] += hs[:3]
    members[3] += hs[3:]
    sizes = _spread(len(naturals))                              # step 4
    ns = _shuffled(naturals)
    k = 0
    for b, n in enumerate(sizes):
        members[b] += ns[k:k + n]
        k += n

    batches = []
    for b in range(4):                                          # step 5
        rest = _shuffled(members[b])
        ordered = (originals if b == 0 else []) + rest
        batches.append([c["skill_id"] for c in ordered])

    # invariants
    pos = {sid: (b, i) for b, ids in enumerate(batches) for i, sid in enumerate(ids)}
    for c in cands:
        if c.get("parent_id"):
            assert pos[c["parent_id"]] < pos[c["skill_id"]], f"{c['skill_id']} before its parent"
    assert sorted(pos) == sorted(by_id), "every candidate in exactly one batch"
    info = {"sizes": [len(b) for b in batches], "natural_slots": sizes,
            "n_natural_non_original": len(naturals)}
    return batches, info
