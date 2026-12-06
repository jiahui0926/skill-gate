"""Cost guard (spec §4.5, §11): no new library run starts if it could exceed the cap.

`spent` is cumulative over everything in the episode cache file (so it covers
every strategy that shares the same `--cache`), plus what this process runs.
The check is done before each library run (up to 48 episodes) with a
conservative estimate: spent + n_todo * estimated cost per episode <= cap.
When the guard trips, BudgetExceeded is raised; everything already run is in
the cache, so rerunning the same command resumes without repeating episodes.
"""
from __future__ import annotations

import json
import logging
from typing import Sequence

from .cache import EpisodeResult
from .paired_test import PairedEvaluator
from .skills import Skill

log = logging.getLogger("budget")


class BudgetExceeded(RuntimeError):
    pass


def episode_cost(extra: dict | None, price_in: float, price_out: float,
                 price_cache: float | None = None) -> float:
    """USD for one episode. Uses the provider-reported cost when there is one
    (OpenRouter); otherwise token usage x prices (USD per million tokens), with
    cache-hit input tokens at `price_cache` (default: the full input price)."""
    extra = extra or {}
    if extra.get("cost_usd") is not None:
        return float(extra["cost_usd"])
    hit = extra.get("cache_hit_tokens", 0) or 0
    pc = price_in if price_cache is None else price_cache
    return ((extra.get("prompt_tokens", 0) - hit) * price_in + hit * pc
            + extra.get("completion_tokens", 0) * price_out) / 1e6


class BudgetedEvaluator(PairedEvaluator):
    def __init__(self, *args, budget_usd: float | None = None, max_episodes: int | None = None,
                 price_in: float = 0.26, price_out: float = 0.38, price_cache: float | None = None,
                 est_episode_usd: float = 0.03, **kw):
        super().__init__(*args, **kw)
        self.budget_usd, self.max_episodes = budget_usd, max_episodes
        self.price_in, self.price_out, self.est_prior = price_in, price_out, est_episode_usd
        self.price_cache = price_cache
        self.spent_usd, self._n_priced = 0.0, 0
        path = getattr(self.cache, "path", None)
        if path is not None and path.exists():
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        self._account(json.loads(line).get("extra"))
        self._last_report = 0

    def _account(self, extra: dict | None) -> None:
        c = episode_cost(extra, self.price_in, self.price_out, self.price_cache)
        self.spent_usd += c
        if c > 0:
            self._n_priced += 1

    def est_episode_usd(self) -> float:
        return self.spent_usd / self._n_priced if self._n_priced else self.est_prior

    def outcomes(self, skills: Sequence[Skill], repeat: int = 0) -> dict[str, EpisodeResult]:
        key = self.key(skills)
        n_todo = sum(1 for t in self.tasks if self.cache.get(key, t.task_id, repeat) is None)
        if n_todo:
            if self.max_episodes is not None and self.episodes_run + n_todo > self.max_episodes:
                raise BudgetExceeded(
                    f"episode cap: {self.episodes_run} run + {n_todo} needed > {self.max_episodes}")
            est = self.spent_usd + n_todo * self.est_episode_usd()
            if self.budget_usd is not None and est > self.budget_usd:
                raise BudgetExceeded(
                    f"budget cap: spent ${self.spent_usd:.2f} + {n_todo} x ${self.est_episode_usd():.4f} "
                    f"= ${est:.2f} > ${self.budget_usd:.2f}")
        return super().outcomes(skills, repeat)

    def _map(self, todo, skills, repeat, key):
        for r in super()._map(todo, skills, repeat, key):
            self._account(r.extra)
            if self.episodes_run + 1 - self._last_report >= 50:
                self._last_report = self.episodes_run + 1
                log.info("spent so far: $%.2f (%d episodes this run)", self.spent_usd, self._last_report)
            yield r
