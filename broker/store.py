"""SQLite persistence (restart safety, DESIGN.md §10).

Every state-changing broker operation writes through to SQLite in the
same call that causes it -- there is no separate in-memory state that
could diverge from disk. On startup the broker reloads jobs, nodes and
usage segments from here and recomputes derived fields (free_gpus,
job_ids-on-node) directly from the jobs table rather than trusting a
possibly-stale cached copy.
"""
from __future__ import annotations

import sqlite3
import threading
from typing import Optional

from broker.models import (
    Job,
    JobState,
    Node,
    NodeState,
    Priority,
    UsageSegment,
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT
);

CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    client_key TEXT UNIQUE NOT NULL,
    team TEXT NOT NULL,
    gpus INTEGER NOT NULL,
    estimated_minutes REAL NOT NULL,
    priority TEXT NOT NULL,
    state TEXT NOT NULL,
    submitted_at REAL NOT NULL,
    started_at REAL,
    ended_at REAL,
    node_id TEXT,
    restart_count INTEGER NOT NULL DEFAULT 0,
    actual_minutes REAL,
    forced_outcome TEXT
);

CREATE TABLE IF NOT EXISTS nodes (
    id TEXT PRIMARY KEY,
    node_type TEXT NOT NULL,
    interruptible INTEGER NOT NULL,
    state TEXT NOT NULL,
    launched_at REAL NOT NULL,
    due_at REAL,
    never_ready INTEGER NOT NULL DEFAULT 0,
    reclaim_pending INTEGER NOT NULL DEFAULT 0,
    ready_at REAL,
    terminated_at REAL,
    current_team TEXT,
    free_gpus INTEGER NOT NULL,
    idle_since REAL
);

CREATE TABLE IF NOT EXISTS segments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    node_id TEXT NOT NULL,
    team TEXT,
    start REAL NOT NULL,
    end REAL
);

CREATE INDEX IF NOT EXISTS idx_jobs_state ON jobs(state);
CREATE INDEX IF NOT EXISTS idx_jobs_node ON jobs(node_id);
CREATE INDEX IF NOT EXISTS idx_segments_node ON segments(node_id);
"""


class Store:
    def __init__(self, path: str):
        self.path = path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(SCHEMA)
            self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    # -- meta (sim clock, rng seed) -----------------------------------
    def set_meta(self, key: str, value: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO meta(key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, value),
            )
            self._conn.commit()

    def get_meta(self, key: str) -> Optional[str]:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM meta WHERE key=?", (key,)
            ).fetchone()
        return row["value"] if row else None

    # -- jobs -----------------------------------------------------------
    def save_job(self, job: Job) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO jobs
                    (id, client_key, team, gpus, estimated_minutes, priority,
                     state, submitted_at, started_at, ended_at, node_id,
                     restart_count, actual_minutes, forced_outcome)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    state=excluded.state,
                    started_at=excluded.started_at,
                    ended_at=excluded.ended_at,
                    node_id=excluded.node_id,
                    restart_count=excluded.restart_count,
                    actual_minutes=excluded.actual_minutes,
                    forced_outcome=excluded.forced_outcome
                """,
                (
                    job.id, job.client_key, job.team, job.gpus,
                    job.estimated_minutes, job.priority.value, job.state.value,
                    job.submitted_at, job.started_at, job.ended_at, job.node_id,
                    job.restart_count, job.actual_minutes,
                    job.forced_outcome.value if job.forced_outcome else None,
                ),
            )
            self._conn.commit()

    def get_job(self, job_id: str) -> Optional[Job]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM jobs WHERE id=?", (job_id,)
            ).fetchone()
        return _row_to_job(row) if row else None

    def get_job_by_client_key(self, client_key: str) -> Optional[Job]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM jobs WHERE client_key=?", (client_key,)
            ).fetchone()
        return _row_to_job(row) if row else None

    def list_jobs(self) -> list[Job]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM jobs").fetchall()
        return [_row_to_job(r) for r in rows]

    # -- nodes ------------------------------------------------------------
    def save_node(self, node: Node) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO nodes
                    (id, node_type, interruptible, state, launched_at, due_at,
                     never_ready, reclaim_pending, ready_at, terminated_at,
                     current_team, free_gpus, idle_since)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    state=excluded.state,
                    due_at=excluded.due_at,
                    never_ready=excluded.never_ready,
                    reclaim_pending=excluded.reclaim_pending,
                    ready_at=excluded.ready_at,
                    terminated_at=excluded.terminated_at,
                    current_team=excluded.current_team,
                    free_gpus=excluded.free_gpus,
                    idle_since=excluded.idle_since
                """,
                (
                    node.id, node.node_type, int(node.interruptible),
                    node.state.value, node.launched_at, node.due_at,
                    int(node.never_ready), int(node.reclaim_pending),
                    node.ready_at, node.terminated_at, node.current_team,
                    node.free_gpus, node.idle_since,
                ),
            )
            self._conn.commit()

    def list_nodes(self) -> list[Node]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM nodes").fetchall()
        nodes = [_row_to_node(r) for r in rows]
        for node in nodes:
            node.job_ids = self._job_ids_on_node(node.id)
            node.segments = self.get_segments(node.id)
        return nodes

    def _job_ids_on_node(self, node_id: str) -> set[str]:
        # 'queued' here means "reserved on a still-LAUNCHING node, not
        # started yet" (see Node.job_ids in models.py) -- not a job
        # sitting unplaced in the general queue. A job only ever has
        # node_id set while it's attached (reserved or running); it's
        # cleared on completion/cancellation (engine._detach_job_from_node),
        # so this can't accidentally pick up a terminal job.
        with self._lock:
            rows = self._conn.execute(
                "SELECT id FROM jobs WHERE node_id=? AND state IN ('queued', 'running')",
                (node_id,),
            ).fetchall()
        return {r["id"] for r in rows}

    # -- usage segments (cost attribution, DESIGN.md §6) ------------------
    def open_segment(self, node_id: str, team: Optional[str], start: float) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO segments(node_id, team, start, end) VALUES (?, ?, ?, NULL)",
                (node_id, team, start),
            )
            self._conn.commit()
            return cur.lastrowid

    def close_open_segment(self, node_id: str, end: float) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE segments SET end=? WHERE node_id=? AND end IS NULL",
                (end, node_id),
            )
            self._conn.commit()

    def get_segments(self, node_id: str) -> list[UsageSegment]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT team, start, end FROM segments WHERE node_id=? ORDER BY start",
                (node_id,),
            ).fetchall()
        return [UsageSegment(team=r["team"], start=r["start"], end=r["end"]) for r in rows]

    def all_segments(self) -> list[tuple[str, UsageSegment]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT node_id, team, start, end FROM segments ORDER BY node_id, start"
            ).fetchall()
        return [
            (r["node_id"], UsageSegment(team=r["team"], start=r["start"], end=r["end"]))
            for r in rows
        ]


def _row_to_job(row: sqlite3.Row) -> Job:
    return Job(
        id=row["id"],
        client_key=row["client_key"],
        team=row["team"],
        gpus=row["gpus"],
        estimated_minutes=row["estimated_minutes"],
        priority=Priority(row["priority"]),
        state=JobState(row["state"]),
        submitted_at=row["submitted_at"],
        started_at=row["started_at"],
        ended_at=row["ended_at"],
        node_id=row["node_id"],
        restart_count=row["restart_count"],
        actual_minutes=row["actual_minutes"],
        forced_outcome=JobState(row["forced_outcome"]) if row["forced_outcome"] else None,
    )


def _row_to_node(row: sqlite3.Row) -> Node:
    return Node(
        id=row["id"],
        node_type=row["node_type"],
        interruptible=bool(row["interruptible"]),
        state=NodeState(row["state"]),
        launched_at=row["launched_at"],
        due_at=row["due_at"],
        never_ready=bool(row["never_ready"]),
        reclaim_pending=bool(row["reclaim_pending"]),
        ready_at=row["ready_at"],
        terminated_at=row["terminated_at"],
        current_team=row["current_team"],
        free_gpus=row["free_gpus"],
        idle_since=row["idle_since"],
    )
