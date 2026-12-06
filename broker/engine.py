"""The Job Broker: ties clock + provider + store + models into the
scheduling engine. See docs/DESIGN.md for the policy reasoning behind
every decision below; this file is the mechanism, not the justification.
"""
from __future__ import annotations

import functools
import threading
import uuid
from typing import Optional

from broker.clock import SimClock
from broker.models import (
    INTERRUPTIBLE_DISCOUNT,
    MAX_NODES_ALIVE,
    MIN_BILLED_SECONDS,
    NODE_TYPES,
    PRIORITY_RANK,
    UNATTRIBUTED_TEAM,
    Job,
    JobState,
    Node,
    NodeState,
    Priority,
    TERMINAL_JOB_STATES,
    smallest_fitting_type,
)
from broker.provider import CapacityUnavailable, FakeCloudProvider
from broker.store import Store

IDLE_REAPER_SWEEP_INTERVAL_S = 60.0           # check every simulated minute
RECLAIM_SWEEP_INTERVAL_S = 5 * 60.0           # DESIGN.md §7
CAPACITY_COOLDOWN_S = 2 * 60.0                # DESIGN.md §3


class JobNotFound(KeyError):
    pass


def _locked(method):
    """Serialize all public entry points on one coarse lock.

    A live server calls into the broker from several request threads
    plus a background heartbeat (see broker/api.py); the in-memory
    job/node dicts aren't otherwise protected. One lock around every
    public method is a simplification appropriate to this service's
    current scale -- documented in docs/DESIGN.md §11 -- not a design
    to carry into a real multi-node deployment.
    """
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return wrapper


class JobBroker:
    def __init__(
        self,
        store: Store,
        clock: SimClock,
        provider: FakeCloudProvider,
        idle_timeout_minutes: float = 10.0,
        fairness_window_hours: float = 24.0,
        use_interruptible_for_low: bool = True,
        use_fairness: bool = True,
    ):
        self.store = store
        self.clock = clock
        self.provider = provider
        self.idle_timeout_s = idle_timeout_minutes * 60.0
        self.fairness_window_s = fairness_window_hours * 3600.0
        self.use_interruptible_for_low = use_interruptible_for_low
        # A/B switch for the trace-replay policy comparison: when False,
        # queue order within a priority tier is plain FIFO by submission
        # time -- no per-team consumption tie-break.
        self.use_fairness = use_fairness

        self.jobs: dict[str, Job] = {}
        self.nodes: dict[str, Node] = {}
        self._cooldown_until: dict[str, float] = {}  # node_type -> sim time
        # RLock, not Lock: some public methods call other public methods
        # (e.g. cancel_job -> get_job) and must not deadlock on themselves.
        self._lock = threading.RLock()

        self._load()
        self._schedule_idle_sweep()
        self._schedule_reclaim_sweep()
        # Drain anything that was already due at the restored clock time
        # (e.g. a job that should have completed while the process was
        # down) so state is consistent immediately, before any external
        # call -- a caller that only reads state right after startup must
        # not see a stale RUNNING/LAUNCHING that's actually long over.
        self.tick(until=self.clock.now())

    # -- ids --------------------------------------------------------------
    @staticmethod
    def _new_id(prefix: str) -> str:
        return f"{prefix}-{uuid.uuid4().hex[:10]}"

    @staticmethod
    def _run_minutes(job: Job) -> float:
        """How long the job actually runs once started. The scheduler
        itself never looks at this for placement/fairness decisions --
        only `_on_job_complete`'s timer uses it -- so normal operation is
        unaffected; only trace replay ever sets `actual_minutes`."""
        return job.actual_minutes if job.actual_minutes is not None else job.estimated_minutes

    # -- restart rehydration (DESIGN.md §10) -------------------------------
    def _load(self) -> None:
        saved_time = self.store.get_meta("sim_time")
        if saved_time is not None:
            self.clock.restore(float(saved_time))
        now = self.clock.now()

        for job in self.store.list_jobs():
            self.jobs[job.id] = job

        for node in self.store.list_nodes():
            self.nodes[node.id] = node
            if node.state == NodeState.LAUNCHING and node.due_at is not None:
                if node.never_ready:
                    self.clock.schedule_at(
                        node.due_at, lambda nid=node.id: self._on_never_ready(nid)
                    )
                else:
                    self.clock.schedule_at(
                        node.due_at, lambda nid=node.id: self._on_node_ready(nid)
                    )
            elif node.state == NodeState.READY and node.reclaim_pending and node.due_at:
                self.clock.schedule_at(
                    node.due_at, lambda nid=node.id: self._on_reclaim(nid)
                )

        for job in self.jobs.values():
            if job.state == JobState.RUNNING and job.started_at is not None:
                due = job.started_at + self._run_minutes(job) * 60.0
                if due <= now:
                    # Would have completed while we were down; finish it
                    # immediately on load rather than silently losing it.
                    self.clock.schedule_at(now, lambda jid=job.id: self._on_job_complete(jid))
                else:
                    self.clock.schedule_at(due, lambda jid=job.id: self._on_job_complete(jid))

    def _persist_clock(self) -> None:
        self.store.set_meta("sim_time", repr(self.clock.now()))

    # -- public API: submission -------------------------------------------
    @_locked
    def submit_job(
        self, client_key: str, team: str, gpus: int, estimated_minutes: float,
        priority: str = "normal",
        actual_minutes: Optional[float] = None,
        forced_outcome: Optional[JobState] = None,
    ) -> Job:
        """`actual_minutes`/`forced_outcome` are trace-replay-only knobs
        (see Job model docstring) -- the public HTTP API never sets them,
        so a real submitter can only ever supply an estimate, never the
        true outcome.
        """
        if gpus not in (1, 2, 4, 8):
            raise ValueError("gpus must be one of 1, 2, 4, 8")
        existing = self.store.get_job_by_client_key(client_key)
        if existing is not None:
            return existing  # idempotent resubmission, DESIGN.md §2

        job = Job(
            id=self._new_id("job"),
            client_key=client_key,
            team=team,
            gpus=gpus,
            estimated_minutes=float(estimated_minutes),
            priority=Priority(priority),
            state=JobState.QUEUED,
            submitted_at=self.clock.now(),
            actual_minutes=actual_minutes,
            forced_outcome=forced_outcome,
        )
        self.jobs[job.id] = job
        self.store.save_job(job)
        self._persist_clock()
        self._run_scheduling_pass()
        return job

    @_locked
    def get_job(self, job_id: str) -> Job:
        job = self.jobs.get(job_id)
        if job is None:
            raise JobNotFound(job_id)
        return job

    @_locked
    def cancel_job(self, job_id: str) -> Job:
        job = self.get_job(job_id)
        if job.state in TERMINAL_JOB_STATES:
            return job
        now = self.clock.now()
        was_running = job.state == JobState.RUNNING
        had_node = job.node_id is not None  # captured before detach clears it
        job.state = JobState.CANCELLED
        job.ended_at = now
        if job.started_at is None:
            job.started_at = now  # never ran; zero-duration for reporting
        if job.node_id:
            node = self.nodes.get(job.node_id)
            if node is not None:
                self._detach_job_from_node(job, node, now)
        self.store.save_job(job)
        self._persist_clock()
        if was_running or had_node:
            self._run_scheduling_pass()
        return job

    @_locked
    def list_queue(self) -> list[Job]:
        return [j for j in self.jobs.values() if j.state == JobState.QUEUED and j.node_id is None]

    @_locked
    def list_nodes(self) -> list[Node]:
        return list(self.nodes.values())

    @_locked
    def list_jobs(self) -> list[Job]:
        return list(self.jobs.values())

    # -- clock-driven processing -------------------------------------------
    @_locked
    def tick(self, until: Optional[float] = None) -> None:
        self.clock.tick(until)
        self._run_scheduling_pass()
        self._persist_clock()

    # -- scheduling (DESIGN.md §3, §5) ------------------------------------
    def _team_recent_gpu_hours(self, team: str, now: float) -> float:
        window_start = now - self.fairness_window_s
        total = 0.0
        for job in self.jobs.values():
            if job.team != team or job.started_at is None:
                continue
            end = job.ended_at if job.ended_at is not None else now
            start = max(job.started_at, window_start)
            if end <= start:
                continue
            total += job.gpus * (end - start) / 3600.0
        return total

    def _queue_order(self, now: float) -> list[Job]:
        queued = self.list_queue()
        if self.use_fairness:
            teams = {j.team for j in queued}
            scores = {t: self._team_recent_gpu_hours(t, now) for t in teams}
        else:
            scores = {}  # plain FIFO within a priority tier
        queued.sort(key=lambda j: (PRIORITY_RANK[j.priority], scores.get(j.team, 0.0), j.submitted_at))
        return queued

    def _alive_node_count(self) -> int:
        return sum(1 for n in self.nodes.values() if n.is_alive())

    def _run_scheduling_pass(self) -> None:
        now = self.clock.now()
        for job in self._queue_order(now):
            self._try_place(job, now)

    def _try_place(self, job: Job, now: float) -> bool:
        # 1. a READY node with room, locked to this team or free of any team.
        ready_candidates = [
            n for n in self.nodes.values()
            if n.state == NodeState.READY
            and not n.reclaim_pending
            and n.free_gpus >= job.gpus
            and n.current_team in (None, job.team)
        ]
        if ready_candidates:
            node = min(ready_candidates, key=lambda n: n.free_gpus - job.gpus)
            self._attach_job_to_node(job, node, now)
            return True

        # 2. a node still LAUNCHING, either already earmarked for this
        #    team (co-reservation) or abandoned (every job that was
        #    reserved on it got cancelled before it became ready, so
        #    current_team reset to None -- it's up for grabs, same as an
        #    idle READY node is in case 1 above. Without the `None`
        #    branch here, an abandoned launching node would sit booting
        #    and billing for nobody until it idle-times-out, while the
        #    scheduler launches a fresh, redundant node instead.
        launching_candidates = [
            n for n in self.nodes.values()
            if n.state == NodeState.LAUNCHING
            and n.current_team in (None, job.team)
            and n.free_gpus >= job.gpus
        ]
        if launching_candidates:
            node = min(launching_candidates, key=lambda n: n.free_gpus - job.gpus)
            self._attach_job_to_node(job, node, now)
            return True

        # 3. launch a new node.
        if self._alive_node_count() >= MAX_NODES_ALIVE:
            return False
        node_type = smallest_fitting_type(job.gpus)
        if self._cooldown_until.get(node_type, 0) > now:
            return False

        try:
            outcome = self.provider.launch(node_type)
        except CapacityUnavailable:
            self._cooldown_until[node_type] = now + CAPACITY_COOLDOWN_S
            return False

        interruptible = job.priority == Priority.LOW and self.use_interruptible_for_low
        node = Node(
            id=self._new_id("node"),
            node_type=node_type,
            interruptible=interruptible,
            state=NodeState.LAUNCHING,
            launched_at=now,
            free_gpus=NODE_TYPES[node_type].gpus,
        )
        if outcome.never_ready:
            node.never_ready = True
            node.due_at = now + outcome.never_ready_timeout_seconds
            self.clock.schedule_at(node.due_at, lambda nid=node.id: self._on_never_ready(nid))
        else:
            node.due_at = now + outcome.ready_delay_seconds
            self.clock.schedule_at(node.due_at, lambda nid=node.id: self._on_node_ready(nid))
        self.nodes[node.id] = node
        self._attach_job_to_node(job, node, now)
        return True

    # -- node/job attachment & cost segments (DESIGN.md §6) ---------------
    def _attach_job_to_node(self, job: Job, node: Node, now: float) -> None:
        if not node.job_ids:
            node.current_team = node.current_team or job.team
            self.store.open_segment(node.id, job.team, now)
            node.idle_since = None
        node.job_ids.add(job.id)
        node.free_gpus -= job.gpus
        job.node_id = node.id
        if node.state == NodeState.READY:
            job.state = JobState.RUNNING
            job.started_at = now
            self.clock.schedule_at(
                now + self._run_minutes(job) * 60.0,
                lambda jid=job.id: self._on_job_complete(jid),
            )
        self.store.save_job(job)
        self.store.save_node(node)

    def _detach_job_from_node(self, job: Job, node: Node, now: float) -> None:
        node.job_ids.discard(job.id)
        node.free_gpus = min(node.total_gpus, node.free_gpus + job.gpus)
        job.node_id = None
        if not node.job_ids:
            self.store.close_open_segment(node.id, now)
            self.store.open_segment(node.id, None, now)
            node.current_team = None
            if node.state == NodeState.READY:
                node.idle_since = now
        self.store.save_node(node)

    # -- node lifecycle events ---------------------------------------------
    def _on_node_ready(self, node_id: str) -> None:
        node = self.nodes.get(node_id)
        if node is None or node.state != NodeState.LAUNCHING:
            return
        now = self.clock.now()
        node.state = NodeState.READY
        node.ready_at = now
        node.due_at = None
        if not node.job_ids:
            node.idle_since = now
        self.store.save_node(node)
        for jid in list(node.job_ids):
            job = self.jobs.get(jid)
            if job is None or job.state != JobState.QUEUED:
                continue
            job.state = JobState.RUNNING
            job.started_at = now
            self.store.save_job(job)
            self.clock.schedule_at(
                now + self._run_minutes(job) * 60.0,
                lambda jid=job.id: self._on_job_complete(jid),
            )
        # Leftover free GPUs on this now-ready node may fit other queued
        # jobs of the same team immediately.
        self._run_scheduling_pass()

    def _on_never_ready(self, node_id: str) -> None:
        node = self.nodes.get(node_id)
        if node is None or node.state != NodeState.LAUNCHING:
            return
        now = self.clock.now()
        self._terminate_node(node, now, NodeState.FAILED_TO_START, requeue=True)

    def _terminate_node(
        self, node: Node, now: float, end_state: NodeState, requeue: bool
    ) -> None:
        # Close whatever segment is open (busy or idle) at termination.
        self.store.close_open_segment(node.id, now)
        for jid in list(node.job_ids):
            job = self.jobs.get(jid)
            if job is None:
                continue
            node.job_ids.discard(jid)
            if requeue:
                job.state = JobState.QUEUED
                job.started_at = None
                job.node_id = None
                job.restart_count += 1
                self.store.save_job(job)
        node.state = end_state
        node.terminated_at = now
        node.due_at = None
        node.current_team = None
        node.idle_since = None
        self.store.save_node(node)
        # A node going away either frees an alive-node slot (may let a
        # previously MAX_NODES-blocked job launch one) or requeues jobs
        # that need a new home right away.
        self._run_scheduling_pass()

    # -- idle reaper (DESIGN.md §8) ----------------------------------------
    def _schedule_idle_sweep(self) -> None:
        self.clock.schedule_after(IDLE_REAPER_SWEEP_INTERVAL_S, self._idle_sweep)

    def _idle_sweep(self) -> None:
        now = self.clock.now()
        for node in list(self.nodes.values()):
            if (
                node.state == NodeState.READY
                and not node.job_ids
                and node.idle_since is not None
                and now - node.idle_since >= self.idle_timeout_s
            ):
                self._terminate_node(node, now, NodeState.TERMINATED, requeue=False)
        self._schedule_idle_sweep()

    # -- interruptible reclaim (DESIGN.md §7) ------------------------------
    def _schedule_reclaim_sweep(self) -> None:
        self.clock.schedule_after(RECLAIM_SWEEP_INTERVAL_S, self._reclaim_sweep)

    def _reclaim_sweep(self) -> None:
        now = self.clock.now()
        elapsed_hours = RECLAIM_SWEEP_INTERVAL_S / 3600.0
        for node in list(self.nodes.values()):
            if (
                node.state == NodeState.READY
                and node.interruptible
                and not node.reclaim_pending
                and self.provider.reclaim_roll(elapsed_hours)
            ):
                node.reclaim_pending = True
                node.due_at = now + 2 * 60.0  # 2 minutes' notice
                self.store.save_node(node)
                self.clock.schedule_at(node.due_at, lambda nid=node.id: self._on_reclaim(nid))
        self._schedule_reclaim_sweep()

    def _on_reclaim(self, node_id: str) -> None:
        node = self.nodes.get(node_id)
        if node is None or node.state != NodeState.READY:
            return
        now = self.clock.now()
        self._terminate_node(node, now, NodeState.TERMINATED, requeue=True)

    # -- job completion -----------------------------------------------------
    def _on_job_complete(self, job_id: str) -> None:
        job = self.jobs.get(job_id)
        if job is None or job.state != JobState.RUNNING:
            return
        now = self.clock.now()
        job.state = job.forced_outcome if job.forced_outcome is not None else JobState.SUCCEEDED
        job.ended_at = now
        node = self.nodes.get(job.node_id) if job.node_id else None
        if node is not None:
            self._detach_job_from_node(job, node, now)
        self.store.save_job(job)
        self._run_scheduling_pass()

    # -- cost report (DESIGN.md §6) -----------------------------------------
    @_locked
    def cost_report(self, window_start: float, window_end: float) -> dict:
        per_team: dict[str, dict[str, float]] = {}

        def bucket(team: str) -> dict[str, float]:
            return per_team.setdefault(team, {"cost": 0.0, "gpu_hours": 0.0})

        # GPU-hours: straight from jobs, independent of node sharing.
        for job in self.jobs.values():
            if job.started_at is None:
                continue
            end = job.ended_at if job.ended_at is not None else self.clock.now()
            start = max(job.started_at, window_start)
            clipped_end = min(end, window_end)
            if clipped_end <= start:
                continue
            bucket(job.team)["gpu_hours"] += job.gpus * (clipped_end - start) / 3600.0

        # Cost: node-lifetime segments, split busy-by-team / idle-prorated.
        by_node: dict[str, list] = {}
        for node_id, seg in self.store.all_segments():
            by_node.setdefault(node_id, []).append(seg)

        for node_id, segs in by_node.items():
            node = self.nodes.get(node_id)
            if node is None:
                continue
            price_s = node.price_per_second()
            lifetime_end = node.terminated_at if node.terminated_at is not None else self.clock.now()
            billed_seconds = max(MIN_BILLED_SECONDS, lifetime_end - node.launched_at)
            # Clip each segment to the report window and to the minimum-
            # billing-adjusted node lifetime for an exact split.
            busy_by_team: dict[str, float] = {}
            idle_total = 0.0
            raw_total = 0.0
            for seg in segs:
                seg_end = seg.end if seg.end is not None else self.clock.now()
                raw_total += max(0.0, seg_end - seg.start)
                clipped_start = max(seg.start, window_start)
                clipped_end = min(seg_end, window_end)
                if clipped_end <= clipped_start:
                    continue
                dur = clipped_end - clipped_start
                if seg.team is None:
                    idle_total += dur
                else:
                    busy_by_team[seg.team] = busy_by_team.get(seg.team, 0.0) + dur

            # Scale factor so segment-second totals reconcile with the
            # 10-minute-minimum-adjusted billed duration of this node.
            scale = billed_seconds / raw_total if raw_total > 0 else 0.0
            total_busy = sum(busy_by_team.values())
            if total_busy > 0:
                for team, dur in busy_by_team.items():
                    bucket(team)["cost"] += dur * scale * price_s
                    bucket(team)["cost"] += (
                        idle_total * scale * price_s * (dur / total_busy)
                    )
            elif idle_total > 0:
                bucket(UNATTRIBUTED_TEAM)["cost"] += idle_total * scale * price_s

        return {
            "window_start": window_start,
            "window_end": window_end,
            "teams": per_team,
            "total_cost": sum(v["cost"] for v in per_team.values()),
        }
