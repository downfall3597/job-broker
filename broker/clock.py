"""Discrete-event simulated clock.

Design (see docs/DESIGN.md §1): delayed effects (node-ready, node-timeout,
idle-reaper sweeps, interruptible reclaim notices, job completion) are
scheduled as callbacks at a future *simulated* timestamp instead of being
implemented with real sleeps. `SimClock.tick()` runs every callback whose
time has come, advancing the clock as it goes.

Two usage modes, same class:

- **manual=True** (tests, trace replay): time only moves when something
  calls `tick(until=...)`. A whole week of trace can be replayed in
  milliseconds of wall time.
- **manual=False** (live HTTP server): `now()` tracks real wall-clock
  time, so a node really does take a handful of real minutes to become
  "ready" in a live demo -- but nothing blocks a thread to make that
  happen. A lightweight background heartbeat (see broker/api.py) just
  calls `tick()` once a second so scheduled events fire close to when
  they're due, without any component sleeping for the actual multi-minute
  delay.
"""
from __future__ import annotations

import heapq
import itertools
import time
from typing import Callable, Optional


class SimClock:
    def __init__(self, start: Optional[float] = None, manual: bool = False):
        self.manual = manual
        self._now: float = start if start is not None else time.time()
        self._heap: list[tuple[float, int, Callable[[], None]]] = []
        self._seq = itertools.count()

    def now(self) -> float:
        if self.manual:
            return self._now
        # Live mode: never go backwards relative to the last tick, but
        # track real time passing between ticks.
        return max(self._now, time.time())

    def schedule_at(self, t: float, callback: Callable[[], None]) -> None:
        heapq.heappush(self._heap, (t, next(self._seq), callback))

    def schedule_after(self, delta_seconds: float, callback: Callable[[], None]) -> None:
        self.schedule_at(self.now() + delta_seconds, callback)

    def pending_count(self) -> int:
        return len(self._heap)

    def tick(self, until: Optional[float] = None) -> int:
        """Run every due callback with time <= `until` (default: now()).

        Returns the number of callbacks executed. Safe to call repeatedly;
        a callback that schedules a new future event just gets picked up
        on a later tick.
        """
        if until is None:
            until = self.now()
        ran = 0
        while self._heap and self._heap[0][0] <= until:
            t, _, cb = heapq.heappop(self._heap)
            self._now = t
            cb()
            ran += 1
        if until > self._now:
            self._now = until
        return ran

    def snapshot(self) -> float:
        """Current simulated time, for persistence."""
        return self._now

    def restore(self, t: float) -> None:
        """Resume from a persisted timestamp (restart safety)."""
        self._now = t
