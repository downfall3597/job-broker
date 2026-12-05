"""Fake cloud provider.

Implements the behaviours the exercise spec asks for:
- launch_node(type) can raise CapacityUnavailable, and such failures come
  in bursts rather than being independent per call (modelled as a simple
  on/off "outage" state per node type, geometrically-distributed length).
- A launched node takes 4-8 simulated minutes to become ready; about 3%
  of launches never become ready and are reported failed after 15
  simulated minutes. Billing starts at launch regardless.
- Interruptible nodes can be reclaimed with 2 minutes' notice; modelled
  as an independent ~5%-per-node-hour check (see docs/DESIGN.md §7).

All randomness goes through a single `random.Random` the caller supplies,
so tests and trace replay can be made deterministic with a fixed seed.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

READY_DELAY_RANGE_MIN = (4.0, 8.0)       # simulated minutes
NEVER_READY_PROBABILITY = 0.03
NEVER_READY_TIMEOUT_MIN = 15.0           # simulated minutes
RECLAIM_NOTICE_MIN = 2.0                 # simulated minutes
# "about 5% of node-hours" of interruptible capacity lost to reclaim.
# Modelled as an hourly Bernoulli check (see DESIGN.md §7) -> per-check
# probability for a check cadence of `reclaim_check_interval_s`.
RECLAIM_SHARE_PER_HOUR = 0.05


class CapacityUnavailable(Exception):
    def __init__(self, node_type: str):
        super().__init__(f"no capacity available for node type {node_type!r}")
        self.node_type = node_type


class FakeCloudProvider:
    """Owns none of the broker's state; it just answers two questions:

    - launch(node_type) -> succeeds (returns delay-until-ready seconds and
      whether this launch will ever become ready) or raises
      CapacityUnavailable.
    - reclaim_roll(node_type, interruptible, elapsed_hours_since_last_check)
      -> bool, whether an interruptible node gets reclaimed this check.

    The broker is responsible for turning these answers into scheduled
    clock events; the provider has no notion of simulated time itself,
    only of "how long until ready" in seconds, which the broker adds to
    its own clock.
    """

    def __init__(self, rng: random.Random):
        self.rng = rng
        # Per-type bursty outage state.
        self._outage_remaining_calls: dict[str, int] = {}

    def launch(self, node_type: str) -> "LaunchOutcome":
        if self._in_outage(node_type):
            raise CapacityUnavailable(node_type)

        # Even outside a modelled "outage", give capacity failures a small
        # baseline chance of starting a new burst.
        if self.rng.random() < 0.02:
            self._start_outage(node_type)
            raise CapacityUnavailable(node_type)

        never_ready = self.rng.random() < NEVER_READY_PROBABILITY
        delay_minutes = self.rng.uniform(*READY_DELAY_RANGE_MIN)
        return LaunchOutcome(
            never_ready=never_ready,
            ready_delay_seconds=delay_minutes * 60.0,
            never_ready_timeout_seconds=NEVER_READY_TIMEOUT_MIN * 60.0,
        )

    def reclaim_roll(self, elapsed_hours: float) -> bool:
        """Independent check: did this interruptible node get reclaimed
        during the last `elapsed_hours` of wall time?
        """
        if elapsed_hours <= 0:
            return False
        p = 1 - (1 - RECLAIM_SHARE_PER_HOUR) ** elapsed_hours
        return self.rng.random() < p

    # -- bursty outage modelling -------------------------------------
    def _in_outage(self, node_type: str) -> bool:
        remaining = self._outage_remaining_calls.get(node_type, 0)
        if remaining <= 0:
            return False
        self._outage_remaining_calls[node_type] = remaining - 1
        return True

    def _start_outage(self, node_type: str) -> None:
        # Geometric-ish burst length: a handful of subsequent launch
        # attempts for this type also fail.
        length = self.rng.randint(2, 5)
        self._outage_remaining_calls[node_type] = length


@dataclass
class LaunchOutcome:
    never_ready: bool
    ready_delay_seconds: float
    never_ready_timeout_seconds: float
