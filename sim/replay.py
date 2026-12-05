"""Replay 01a_trace.csv through the simulator (requirement 8).

Usage:
    python -m sim.replay [--trace data/01a_trace.csv] [--seed 20250303]

Prints, for the default policy and one alternative:
  - what data-cleaning was applied to the trace and why (the exercise
    says the data is "deliberately imperfect" and asks us to decide)
  - wait-time percentiles (p50/p90/p99) per team
  - total cost and cost per team
  - a short comparison between the two scheduling policies

See docs/DESIGN.md for the policies themselves; this file only drives
the engine and reports what happened.
"""
from __future__ import annotations

import argparse
import csv
import random
import statistics
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from broker.clock import SimClock
from broker.engine import JobBroker
from broker.models import JobState, Priority
from broker.provider import FakeCloudProvider
from broker.store import Store

VALID_GPU_TIERS = (1, 2, 4, 8)


@dataclass
class TraceRow:
    row_index: int
    submitted_at: float  # UTC epoch seconds
    team: str
    gpus: int
    estimated_minutes: float
    actual_minutes: float
    priority: str
    outcome: str
    gpu_was_fixed: bool = False
    original_gpus: int = 0


def parse_timestamp(raw: str) -> float:
    """ISO8601, UTC unless the row states an explicit offset (a handful
    of rows in the trace do -- e.g. `...-07:00`). `fromisoformat` handles
    both forms once a bare trailing 'Z' is normalized to '+00:00'."""
    s = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).timestamp()


def nearest_valid_gpu_tier(n: int) -> int:
    """Round up to the smallest valid tier that covers the request,
    capped at the largest node size (8) since nothing bigger exists."""
    for tier in VALID_GPU_TIERS:
        if tier >= n:
            return tier
    return VALID_GPU_TIERS[-1]


def load_trace(path: str) -> tuple[list[TraceRow], dict[str, int]]:
    """Load and clean the trace. Returns (rows sorted by submitted_at,
    a dict of cleaning-step -> count for the printed report).

    Problems found in this trace and what we do about them (the exercise
    explicitly asks us to decide and say how):

    1. ~15 rows are not in submitted_at order (a few are minutes to
       hours earlier than the row before them -- looks like log lines
       from more than one source merged out of order). The simulator's
       clock can only move forward, and a real intake queue would see
       jobs in arrival order anyway, so we sort the whole trace by
       submitted_at before replay.
    2. 15 rows carry an explicit non-UTC offset (e.g. `-07:00`,
       `+01:00`) rather than `Z`. These are parsed as the offset they
       state and converted to UTC, per the spec's "UTC unless stated."
       A naive parser that only understood `Z` would silently
       mis-order these.
    3. Two rows request an invalid GPU count (3 and 16 -- no such node
       exists; the catalogue only has 1/4/8-GPU nodes and jobs are only
       ever supposed to ask for 1/2/4/8). We round up to the nearest
       real tier the provider can actually give (3 -> 4, 16 -> 8,
       capped since nothing bigger than gpu-l exists) rather than
       dropping the row -- dropping would silently lose a job that a
       real intake system would still have to place somehow.
    4. 13 rows are byte-for-byte duplicates of another row. Nothing in
       the trace identifies them as retries (there's no id/key column),
       so we do not collapse them under the idempotency rule -- that
       rule is about a *client* resending the *same* key, not about two
       rows looking alike. Each row gets its own synthetic
       `client_key` (`trace-<index>`), so duplicate-looking rows become
       two independent jobs, which is the reading that doesn't throw
       away data on a coincidence.
    """
    with open(path, newline="") as f:
        raw_rows = list(csv.DictReader(f))

    stats = {
        "total_rows": len(raw_rows),
        "gpu_count_fixed": 0,
        "exact_duplicate_rows": 0,
        "non_utc_offset_rows": 0,
        "out_of_order_rows": 0,
    }
    seen = set()
    rows: list[TraceRow] = []
    for i, r in enumerate(raw_rows):
        if not r["submitted_at"].endswith("Z"):
            stats["non_utc_offset_rows"] += 1
        key = tuple(r.items())
        if key in seen:
            stats["exact_duplicate_rows"] += 1
        seen.add(key)

        gpus = int(r["gpus"])
        fixed_gpus = nearest_valid_gpu_tier(gpus)
        was_fixed = fixed_gpus != gpus
        if was_fixed:
            stats["gpu_count_fixed"] += 1

        rows.append(TraceRow(
            row_index=i,
            submitted_at=parse_timestamp(r["submitted_at"]),
            team=r["team"],
            gpus=fixed_gpus,
            estimated_minutes=float(r["estimated_minutes"]),
            actual_minutes=float(r["actual_minutes"]),
            priority=r["priority"],
            outcome=r["outcome"],
            gpu_was_fixed=was_fixed,
            original_gpus=gpus,
        ))

    ordered = sorted(rows, key=lambda row: row.submitted_at)
    stats["out_of_order_rows"] = sum(
        1 for i in range(1, len(rows)) if rows[i].submitted_at < rows[i - 1].submitted_at
    )
    return ordered, stats


def percentile(values: list[float], p: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * (p / 100.0)
    f, c = int(k), min(int(k) + 1, len(s) - 1)
    if f == c:
        return s[f]
    return s[f] + (s[c] - s[f]) * (k - f)


def run_replay(
    rows: list[TraceRow], seed: int, use_fairness: bool = True,
    use_interruptible_for_low: bool = True,
) -> JobBroker:
    store = Store(":memory:")
    start = rows[0].submitted_at
    clock = SimClock(start=start, manual=True)
    provider = FakeCloudProvider(random.Random(seed))
    broker = JobBroker(
        store, clock, provider,
        idle_timeout_minutes=10.0,
        fairness_window_hours=24.0,
        use_interruptible_for_low=use_interruptible_for_low,
        use_fairness=use_fairness,
    )

    for row in rows:
        broker.tick(until=row.submitted_at)
        broker.submit_job(
            client_key=f"trace-{row.row_index}",
            team=row.team,
            gpus=row.gpus,
            estimated_minutes=row.estimated_minutes,
            priority=row.priority,
            actual_minutes=row.actual_minutes,
            forced_outcome=JobState(row.outcome),
        )

    # Flush everything: run far enough past the last submission that
    # every job placed, ran its actual duration, and every node that
    # should be idle-reaped has been. 14 days comfortably covers the
    # longest job (actual_minutes max in this trace is a few hours) plus
    # any capacity-cooldown/requeue churn.
    broker.tick(until=rows[-1].submitted_at + 14 * 24 * 3600)
    return broker


def summarize(broker: JobBroker, rows: list[TraceRow]) -> dict:
    window_start = rows[0].submitted_at
    window_end = rows[-1].submitted_at + 14 * 24 * 3600
    cost = broker.cost_report(window_start, window_end)

    wait_by_team: dict[str, list[float]] = {}
    still_queued = 0
    for job in broker.list_jobs():
        if job.started_at is None:
            still_queued += 1
            continue
        wait_minutes = (job.started_at - job.submitted_at) / 60.0
        wait_by_team.setdefault(job.team, []).append(wait_minutes)

    team_report = {}
    for team, waits in sorted(wait_by_team.items()):
        team_report[team] = {
            "n": len(waits),
            "p50_wait_min": round(percentile(waits, 50), 2),
            "p90_wait_min": round(percentile(waits, 90), 2),
            "p99_wait_min": round(percentile(waits, 99), 2),
            "mean_wait_min": round(statistics.mean(waits), 2),
            "cost": round(cost["teams"].get(team, {}).get("cost", 0.0), 2),
            "gpu_hours": round(cost["teams"].get(team, {}).get("gpu_hours", 0.0), 2),
        }

    return {
        "teams": team_report,
        "total_cost": round(cost["total_cost"], 2),
        "unattributed_cost": round(
            cost["teams"].get("_unattributed", {}).get("cost", 0.0), 2
        ),
        "jobs_never_started": still_queued,
        "restarts_total": sum(j.restart_count for j in broker.list_jobs()),
    }


def print_report(title: str, summary: dict) -> None:
    print(f"\n=== {title} ===")
    print(f"total cost: ${summary['total_cost']}  "
          f"(unattributed: ${summary['unattributed_cost']})  "
          f"jobs never started: {summary['jobs_never_started']}  "
          f"requeue/restarts: {summary['restarts_total']}")
    print(f"{'team':<10} {'n':>4} {'p50':>8} {'p90':>8} {'p99':>8} {'mean':>8} {'cost':>10} {'gpu-hrs':>9}")
    for team, s in summary["teams"].items():
        print(f"{team:<10} {s['n']:>4} {s['p50_wait_min']:>8} {s['p90_wait_min']:>8} "
              f"{s['p99_wait_min']:>8} {s['mean_wait_min']:>8} {s['cost']:>10} {s['gpu_hours']:>9}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", default="data/01a_trace.csv")
    parser.add_argument("--seed", type=int, default=20250303)
    args = parser.parse_args()

    rows, clean_stats = load_trace(args.trace)
    print("=== Trace cleaning ===")
    for k, v in clean_stats.items():
        print(f"  {k}: {v}")

    fair = run_replay(rows, seed=args.seed, use_fairness=True)
    print_report("Default policy: priority + per-team fair-share tie-break", summarize(fair, rows))

    fifo = run_replay(rows, seed=args.seed, use_fairness=False)
    print_report("Alternative policy: priority + plain FIFO (no fairness tie-break)", summarize(fifo, rows))


if __name__ == "__main__":
    main()
