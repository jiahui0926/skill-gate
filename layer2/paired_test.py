"""Layer 2: whole-batch paired admission test.

For a library L and a batch B (already deduplicated by Layer 1):

    1. run the agent with L      on the same validation tasks  (cached)
    2. run the agent with L + B  on the same validation tasks
    3. per task, pair the two outcomes:
           fixed  = tasks that fail with L and succeed with L + B
           broken = tasks that succeed with L and fail with L + B
    4. admit the whole batch iff   fixed >= broken   and   broken <= noise

"noise" is how many tasks flip success -> fail when *nothing* changes: we run
the same library twice (an A/A test) and count one-direction flips. DeepSeek
at temperature 0 is still not fully deterministic, so a batch that "breaks"
no more tasks than an A/A rerun does is not distinguishable from noise.

If a batch fails, Layer 3 (bisection) calls `AdmissionGate.test` on halves;
baselines are cached, so each half costs only one run of L + half.
"""
from __future__ import annotations

import logging
import math
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from itertools import combinations
from typing import Callable, Protocol, Sequence

import numpy as np

from .cache import EpisodeCache, EpisodeResult
from .skills import Skill, library_key
from .tasks import Task

log = logging.getLogger("layer2")


# --------------------------------------------------------------------------- #
# Runner interface: anything that can play one episode.
# --------------------------------------------------------------------------- #
class Runner(Protocol):
    executor: str  # "thread" or "process"

    def run(self, task: Task, skills: Sequence[Skill], repeat: int) -> EpisodeResult: ...


def _run_one(runner: Runner, task: Task, skills: Sequence[Skill], repeat: int, lib_key: str):
    try:
        r = runner.run(task, list(skills), repeat)
    except Exception as e:  # keep the batch going; crashed episodes are retried / dropped
        r = EpisodeResult(task.task_id, False, 0, error=f"{type(e).__name__}: {e}")
    r.library_key, r.repeat, r.task_type = lib_key, repeat, task.task_type
    return r


class PairedEvaluator:
    """Runs (and caches) one library on the fixed validation tasks."""

    def __init__(self, runner: Runner, tasks: Sequence[Task], cache: EpisodeCache,
                 workers: int = 1, max_retries: int = 2):
        self.runner, self.tasks, self.cache = runner, list(tasks), cache
        self.workers, self.max_retries = workers, max_retries
        self.episodes_run = 0

    def key(self, skills: Sequence[Skill]) -> str:
        """Cache key: the library, salted with the runner's settings if it has a signature."""
        return library_key(skills, getattr(self.runner, "signature", ""))

    def outcomes(self, skills: Sequence[Skill], repeat: int = 0) -> dict[str, EpisodeResult]:
        key = self.key(skills)
        todo = [t for t in self.tasks if self.cache.get(key, t.task_id, repeat) is None]
        for attempt in range(self.max_retries + 1):
            if not todo:
                break
            log.info("library %s (%d skills) repeat %d: running %d episodes%s", key, len(skills),
                     repeat, len(todo), f" (retry {attempt})" if attempt else "")
            failed = []
            for r in self._map(todo, skills, repeat, key):
                self.episodes_run += 1
                self.cache.put(r)
                if r.error:
                    log.warning("episode %s crashed: %s", r.task_id, r.error)
                    failed.append(r.task_id)
            todo = [t for t in todo if t.task_id in failed]
        out = {}
        for t in self.tasks:
            r = self.cache.get(key, t.task_id, repeat)
            if r is not None:
                out[t.task_id] = r
        return out

    def _map(self, todo, skills, repeat, key):
        if self.workers <= 1:
            for t in todo:
                yield _run_one(self.runner, t, skills, repeat, key)
            return
        Pool = ProcessPoolExecutor if getattr(self.runner, "executor", "thread") == "process" \
            else ThreadPoolExecutor
        with Pool(max_workers=self.workers) as ex:
            futs = [ex.submit(_run_one, self.runner, t, list(skills), repeat, key) for t in todo]
            for f in as_completed(futs):
                yield f.result()


# --------------------------------------------------------------------------- #
# Paired comparison
# --------------------------------------------------------------------------- #
@dataclass
class PairedResult:
    n: int
    fixed: list[str]
    broken: list[str]
    both_success: int
    both_fail: int
    base_success_rate: float
    new_success_rate: float
    delta: float                       # new - base, in success-rate points (0..1)
    ci95: tuple[float, float]          # paired bootstrap CI of delta
    mcnemar_p_two_sided: float         # exact McNemar (sign test on discordant pairs)
    per_type: dict[str, dict] = field(default_factory=dict)
    dropped: list[str] = field(default_factory=list)  # tasks missing on either side
    base_avg_steps: float = 0.0
    new_avg_steps: float = 0.0

    @property
    def n_fixed(self) -> int:
        return len(self.fixed)

    @property
    def n_broken(self) -> int:
        return len(self.broken)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value for discordant counts b, c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_bootstrap_ci(base: np.ndarray, new: np.ndarray, n_boot: int = 10_000,
                        seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    if len(base) == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    diff = new.astype(float) - base.astype(float)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return (float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2)))


def compare(base: dict[str, EpisodeResult], new: dict[str, EpisodeResult]) -> PairedResult:
    ids = [t for t in base if t in new]
    dropped = sorted(set(base) ^ set(new))
    b = np.array([base[t].success for t in ids], dtype=bool)
    n = np.array([new[t].success for t in ids], dtype=bool)
    fixed = [t for t, x, y in zip(ids, b, n) if not x and y]
    broken = [t for t, x, y in zip(ids, b, n) if x and not y]

    per_type: dict[str, dict] = {}
    for t, x, y in zip(ids, b, n):
        tt = base[t].task_type or "?"
        d = per_type.setdefault(tt, {"n": 0, "base": 0, "new": 0, "fixed": 0, "broken": 0})
        d["n"] += 1
        d["base"] += int(x)
        d["new"] += int(y)
        d["fixed"] += int(not x and y)
        d["broken"] += int(x and not y)

    return PairedResult(
        n=len(ids), fixed=fixed, broken=broken,
        both_success=int((b & n).sum()), both_fail=int((~b & ~n).sum()),
        base_success_rate=float(b.mean()) if len(ids) else 0.0,
        new_success_rate=float(n.mean()) if len(ids) else 0.0,
        delta=float(n.mean() - b.mean()) if len(ids) else 0.0,
        ci95=paired_bootstrap_ci(b, n),
        mcnemar_p_two_sided=mcnemar_exact(len(fixed), len(broken)),
        per_type=per_type, dropped=dropped,
        base_avg_steps=float(np.mean([base[t].steps for t in ids])) if ids else 0.0,
        new_avg_steps=float(np.mean([new[t].steps for t in ids])) if ids else 0.0,
    )


# --------------------------------------------------------------------------- #
# Noise calibration (A/A test)
# --------------------------------------------------------------------------- #
@dataclass
class NoiseEstimate:
    threshold: int                       # max "broken" count still treated as noise
    pairs: list[dict]                    # per A/A pair: success->fail and fail->success flips
    success_rates: list[float]
    floor: int

    def to_dict(self) -> dict:
        return asdict(self)


def calibrate_noise(evaluator: PairedEvaluator, skills: Sequence[Skill],
                    n_repeats: int = 2, floor: int = 1) -> NoiseEstimate:
    """Run the same library `n_repeats` times and count how many tasks flip.

    threshold = max(floor, max over repeat pairs and both directions of the
    one-direction flip count). Using the max of both directions makes the
    threshold symmetric: by chance a rerun can lose as many tasks as it gains.
    """
    if n_repeats < 2:
        return NoiseEstimate(threshold=floor, pairs=[], success_rates=[], floor=floor)
    runs = [evaluator.outcomes(skills, repeat=r) for r in range(n_repeats)]
    pairs, worst = [], 0
    for i, j in combinations(range(n_repeats), 2):
        pr = compare(runs[i], runs[j])
        pairs.append({"runs": [i, j], "success_to_fail": pr.n_broken,
                      "fail_to_success": pr.n_fixed})
        worst = max(worst, pr.n_broken, pr.n_fixed)
    rates = [float(np.mean([r.success for r in run.values()])) for run in runs]
    return NoiseEstimate(threshold=max(floor, worst), pairs=pairs, success_rates=rates, floor=floor)


def spec_k(f: int) -> int:
    """Spec §7.2: k = max(1, ceil(f / 2)), where f is the number of tasks whose
    outcome differs (either direction) between two identical runs (repeat 0 vs 1)."""
    return max(1, math.ceil(f / 2))


def flip_noise_f(noise: NoiseEstimate) -> int | None:
    """f for the spec rule: total flips between repeat 0 and repeat 1."""
    for p in noise.pairs:
        if list(p["runs"]) == [0, 1]:
            return p["success_to_fail"] + p["fail_to_success"]
    return None


# --------------------------------------------------------------------------- #
# The gate
# --------------------------------------------------------------------------- #
@dataclass
class Decision:
    admit: bool
    reason: str
    batch_ids: list[str]
    library_size_before: int
    noise_threshold: int
    paired: PairedResult

    def to_dict(self) -> dict:
        d = asdict(self)
        d["paired"]["n_fixed"] = self.paired.n_fixed
        d["paired"]["n_broken"] = self.paired.n_broken
        return d


def admission_rule(fixed: int, broken: int, noise: int,
                   per_type: dict[str, dict] | None = None,
                   per_type_max_broken: int | None = None) -> tuple[bool, str]:
    """The rule from the method figure, plus an optional per-type guard.

    A wrong-step variant usually damages one task type (a bad heat skill breaks
    heat tasks), while A/A noise is spread over all types. With the guard on,
    a batch is also rejected if any single type has more than
    `per_type_max_broken` broken tasks, which catches a harmful skill whose
    damage is hidden by gains elsewhere in the same batch. Off by default.
    """
    if fixed < broken:
        return False, f"fixed ({fixed}) < broken ({broken})"
    if broken > noise:
        return False, f"broken ({broken}) > noise threshold ({noise})"
    if per_type_max_broken is not None and per_type:
        bad = {t: d["broken"] for t, d in per_type.items() if d["broken"] > per_type_max_broken}
        if bad:
            return False, f"broken concentrated in one task type {bad} (> {per_type_max_broken})"
    return True, f"fixed ({fixed}) >= broken ({broken}) and broken <= noise ({noise})"


class AdmissionGate:
    """Layer 2. `test` is also the primitive Layer 3 (bisection) calls on halves."""

    def __init__(self, evaluator: PairedEvaluator, noise_threshold: int,
                 per_type_max_broken: int | None = None):
        self.evaluator = evaluator
        self.noise_threshold = noise_threshold
        self.per_type_max_broken = per_type_max_broken

    def test(self, library: Sequence[Skill], batch: Sequence[Skill]) -> Decision:
        base = self.evaluator.outcomes(library)                       # cached after first time
        new = self.evaluator.outcomes(list(library) + list(batch))
        pr = compare(base, new)
        ok, why = admission_rule(pr.n_fixed, pr.n_broken, self.noise_threshold,
                                 pr.per_type, self.per_type_max_broken)
        log.info("batch %s: base %.3f -> new %.3f | fixed %d broken %d | %s",
                 [s.id for s in batch], pr.base_success_rate, pr.new_success_rate,
                 pr.n_fixed, pr.n_broken, "ADMIT" if ok else "REJECT")
        return Decision(ok, why, [s.id for s in batch], len(library), self.noise_threshold, pr)

    def run_stream(
        self,
        library: Sequence[Skill],
        batches: Sequence[Sequence[Skill]],
        on_reject: Callable[["AdmissionGate", list[Skill], list[Skill], Decision], list[Skill]] | None = None,
    ) -> tuple[list[Skill], list[dict]]:
        """Process batches in order. Admitted batches are appended to the library.

        on_reject(gate, library, batch, decision) -> skills_to_admit is the
        Layer 3 hook: it receives a rejected batch and returns the subset that
        should still be admitted (e.g. found by bisection). Default: reject all.
        """
        lib = list(library)
        log_rows = []
        for bi, batch in enumerate(batches):
            batch = list(batch)
            d = self.test(lib, batch)
            row = {"batch_index": bi, "layer": 2, **d.to_dict()}
            if d.admit:
                lib = lib + batch
                row["admitted_ids"] = [s.id for s in batch]
            else:
                rescued = on_reject(self, lib, batch, d) if on_reject else []
                lib = lib + list(rescued)
                row["admitted_ids"] = [s.id for s in rescued]
            row["rejected_ids"] = [s.id for s in batch if s.id not in row["admitted_ids"]]
            row["library_size_after"] = len(lib)
            log_rows.append(row)
        return lib, log_rows
