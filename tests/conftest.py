import os
import random
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from broker.clock import SimClock
from broker.engine import JobBroker
from broker.provider import FakeCloudProvider
from broker.store import Store


class NoFailureProvider(FakeCloudProvider):
    """Deterministic provider for tests that aren't about failure handling:
    every launch succeeds, no never-ready, fixed mid-range ready delay."""

    def launch(self, node_type):
        from broker.provider import LaunchOutcome
        return LaunchOutcome(
            never_ready=False, ready_delay_seconds=6 * 60.0,
            never_ready_timeout_seconds=15 * 60.0,
        )

    def reclaim_roll(self, elapsed_hours):
        return False


@pytest.fixture
def db_path(tmp_path):
    return str(tmp_path / "test.db")


@pytest.fixture
def broker(db_path):
    store = Store(db_path)
    clock = SimClock(start=0.0, manual=True)
    provider = NoFailureProvider(random.Random(1))
    b = JobBroker(store, clock, provider, idle_timeout_minutes=10)
    yield b
    store.close()


@pytest.fixture
def make_broker(db_path):
    """Factory so a test can build >1 broker instance against the same db
    (for restart-safety tests) or a fresh db path."""
    stores = []

    def _make(path=None, idle_timeout_minutes=10.0, seed=1, provider_cls=NoFailureProvider,
               fairness_window_hours=24.0):
        p = path or db_path
        store = Store(p)
        stores.append(store)
        clock = SimClock(start=0.0, manual=True)
        provider = provider_cls(random.Random(seed))
        return JobBroker(
            store, clock, provider,
            idle_timeout_minutes=idle_timeout_minutes,
            fairness_window_hours=fairness_window_hours,
        )

    yield _make
    for s in stores:
        s.close()
