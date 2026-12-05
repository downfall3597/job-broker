"""Live entrypoint: `python -m broker.main`.

Config via environment variables (all optional):
  BROKER_DB               sqlite file path (default: ./brokerdata.db)
  BROKER_IDLE_TIMEOUT_MIN idle reaper timeout in minutes (default: 10)
  BROKER_FAIRNESS_HOURS   fairness rolling window in hours (default: 24)
  BROKER_SEED             provider RNG seed (default: unset -> random)
  BROKER_PORT             HTTP port (default: 8000)
"""
from __future__ import annotations

import os
import random

import uvicorn

from broker.api import create_app, start_heartbeat
from broker.clock import SimClock
from broker.engine import JobBroker
from broker.provider import FakeCloudProvider
from broker.store import Store


def build_broker() -> JobBroker:
    db_path = os.environ.get("BROKER_DB", "./brokerdata.db")
    idle_timeout = float(os.environ.get("BROKER_IDLE_TIMEOUT_MIN", "10"))
    fairness_hours = float(os.environ.get("BROKER_FAIRNESS_HOURS", "24"))
    seed_env = os.environ.get("BROKER_SEED")
    rng = random.Random(int(seed_env)) if seed_env else random.Random()

    store = Store(db_path)
    clock = SimClock(manual=False)  # wall-clock-tracking, live mode
    provider = FakeCloudProvider(rng)
    return JobBroker(
        store, clock, provider,
        idle_timeout_minutes=idle_timeout,
        fairness_window_hours=fairness_hours,
    )


broker = build_broker()
app = create_app(broker)
start_heartbeat(broker)


if __name__ == "__main__":
    port = int(os.environ.get("BROKER_PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)
