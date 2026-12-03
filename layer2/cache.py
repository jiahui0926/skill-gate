"""Append-only JSONL cache of episode outcomes.

Key = (library_key, task_id, repeat). Because the same library is evaluated
many times (baseline of every batch, every bisection half in Layer 3), caching
is what keeps the episode budget small: the baseline is run once, and when a
batch is admitted its "library + batch" run *becomes* the next baseline for
free.
"""
from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class EpisodeResult:
    task_id: str
    success: bool
    steps: int
    library_key: str = ""
    repeat: int = 0
    task_type: str | None = None
    error: str | None = None          # set if the episode crashed (API error etc.)
    extra: dict = field(default_factory=dict)


class EpisodeCache:
    def __init__(self, path: str | Path | None):
        self.path = Path(path) if path else None
        self._data: dict[tuple[str, str, int], EpisodeResult] = {}
        self._lock = threading.Lock()
        if self.path and self.path.exists():
            with open(self.path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    d = json.loads(line)
                    r = EpisodeResult(**d)
                    if r.error is None:  # never reuse crashed episodes
                        self._data[(r.library_key, r.task_id, r.repeat)] = r

    def get(self, lib_key: str, task_id: str, repeat: int) -> EpisodeResult | None:
        return self._data.get((lib_key, task_id, repeat))

    def put(self, r: EpisodeResult) -> None:
        with self._lock:
            if r.error is None:
                self._data[(r.library_key, r.task_id, r.repeat)] = r
            if self.path:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")

    def __len__(self) -> int:
        return len(self._data)
