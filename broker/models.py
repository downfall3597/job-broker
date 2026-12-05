"""Core data model: enums, node-type catalogue, Job and Node records."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class Priority(str, Enum):
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"


# Ordering for queue sort: lower number = served first.
PRIORITY_RANK = {Priority.HIGH: 0, Priority.NORMAL: 1, Priority.LOW: 2}


class JobState(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


TERMINAL_JOB_STATES = {JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED}


class NodeState(str, Enum):
    LAUNCHING = "launching"
    READY = "ready"
    TERMINATED = "terminated"
    FAILED_TO_START = "failed_to_start"


@dataclass(frozen=True)
class NodeTypeSpec:
    name: str
    gpus: int
    price_per_hour: float


NODE_TYPES: dict[str, NodeTypeSpec] = {
    "gpu-s": NodeTypeSpec("gpu-s", 1, 1.00),
    "gpu-m": NodeTypeSpec("gpu-m", 4, 4.50),
    "gpu-l": NodeTypeSpec("gpu-l", 8, 8.50),
}

INTERRUPTIBLE_DISCOUNT = 0.35  # interruptible nodes cost this fraction of on-demand
MAX_NODES_ALIVE = 10
MIN_BILLED_SECONDS = 10 * 60  # 10-minute minimum billing per node
UNATTRIBUTED_TEAM = "_unattributed"


def smallest_fitting_type(gpus_needed: int) -> str:
    """Smallest node type whose GPU count covers the request.

    1 -> gpu-s, 2 or 4 -> gpu-m (no 2-GPU node type exists), 8 -> gpu-l.
    """
    for name in ("gpu-s", "gpu-m", "gpu-l"):
        if NODE_TYPES[name].gpus >= gpus_needed:
            return name
    raise ValueError(f"no node type fits {gpus_needed} GPUs")


def price_per_second(node_type: str, interruptible: bool) -> float:
    spec = NODE_TYPES[node_type]
    hourly = spec.price_per_hour * (INTERRUPTIBLE_DISCOUNT if interruptible else 1.0)
    return hourly / 3600.0


@dataclass
class Job:
    id: str
    client_key: str
    team: str
    gpus: int
    estimated_minutes: float
    priority: Priority
    state: JobState = JobState.QUEUED
    submitted_at: float = 0.0
    started_at: Optional[float] = None
    ended_at: Optional[float] = None
    node_id: Optional[str] = None
    # Bumped each time an interruptible reclaim bounces this job back to
    # the queue, so we can see/report restart churn.
    restart_count: int = 0
    # Trace-replay only (DESIGN.md / sim/replay.py): the scheduler itself
    # only ever sees `estimated_minutes` for placement/fairness decisions
    # -- these two fields let a replay driver say what *actually*
    # happens once the job starts running, independent of the estimate.
    # Never set by the public HTTP API.
    actual_minutes: Optional[float] = None
    forced_outcome: Optional[JobState] = None

    def gpu_hours(self) -> float:
        if self.started_at is None:
            return 0.0
        end = self.ended_at if self.ended_at is not None else self.started_at
        return self.gpus * max(0.0, (end - self.started_at) / 3600.0)


@dataclass
class UsageSegment:
    """One contiguous stretch of a node's life: a team occupying it, or
    idle. Closed when the occupying team's job count drops back to zero
    (team=None segment follows) or the node terminates.
    """
    team: Optional[str]  # None = idle segment
    start: float
    end: Optional[float] = None


@dataclass
class Node:
    id: str
    node_type: str
    interruptible: bool
    state: NodeState = NodeState.LAUNCHING
    launched_at: float = 0.0
    # While LAUNCHING: the simulated time the next transition (ready, or
    # never-ready timeout) is due. Persisted so a restart can recompute
    # the pending timer from an absolute timestamp instead of re-rolling
    # randomness (DESIGN.md §10).
    # While READY and interruptible: reused to mean "scheduled reclaim
    # time" once a reclaim notice has fired (see broker/engine.py).
    due_at: Optional[float] = None
    never_ready: bool = False
    reclaim_pending: bool = False
    ready_at: Optional[float] = None       # set once actually READY
    terminated_at: Optional[float] = None
    current_team: Optional[str] = None
    free_gpus: int = 0
    # Set when a READY node's job_ids becomes empty; cleared when a job
    # attaches again. Drives the idle reaper (DESIGN.md §8). Deliberately
    # separate from the cost-attribution idle *segment*, which starts
    # ticking as soon as job_ids empties regardless of launching/ready.
    idle_since: Optional[float] = None
    job_ids: set[str] = field(default_factory=set)
    segments: list[UsageSegment] = field(default_factory=list)

    @property
    def total_gpus(self) -> int:
        return NODE_TYPES[self.node_type].gpus

    def price_per_second(self) -> float:
        return price_per_second(self.node_type, self.interruptible)

    def is_alive(self) -> bool:
        return self.state in (NodeState.LAUNCHING, NodeState.READY)
