"""HTTP API for the Job Broker.

Endpoints (see README.md for the full reference and example calls):

  POST   /jobs                  submit a job (idempotent on client_key)
  GET    /jobs/{job_id}         get one job
  POST   /jobs/{job_id}/cancel  cancel a queued or running job
  GET    /jobs                  list all jobs (optional ?team=, ?state=)
  GET    /queue                 list currently-queued (unplaced) jobs
  GET    /nodes                 list nodes (alive and historical)
  GET    /cost?start=&end=      GPU-hours and cost per team for a window
  POST   /admin/advance_time    jump the simulated clock forward N seconds
  GET    /healthz               liveness check

Every handler ticks the clock to "now" before acting (DESIGN.md §1), so
state is always caught up to the current simulated time even without the
background heartbeat.
"""
from __future__ import annotations

import time
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from broker.engine import JobBroker, JobNotFound
from broker.models import Job, Node


# -- request/response schemas ----------------------------------------------
class SubmitJobRequest(BaseModel):
    client_key: str = Field(..., description="Caller-supplied idempotency key")
    team: str
    gpus: int = Field(..., description="1, 2, 4 or 8")
    estimated_minutes: float = Field(..., gt=0)
    priority: str = Field("normal", description="low | normal | high")


class JobResponse(BaseModel):
    id: str
    client_key: str
    team: str
    gpus: int
    estimated_minutes: float
    priority: str
    state: str
    submitted_at: float
    started_at: Optional[float]
    ended_at: Optional[float]
    node_id: Optional[str]
    restart_count: int

    @staticmethod
    def from_job(job: Job) -> "JobResponse":
        return JobResponse(
            id=job.id, client_key=job.client_key, team=job.team, gpus=job.gpus,
            estimated_minutes=job.estimated_minutes, priority=job.priority.value,
            state=job.state.value, submitted_at=job.submitted_at,
            started_at=job.started_at, ended_at=job.ended_at, node_id=job.node_id,
            restart_count=job.restart_count,
        )


class NodeResponse(BaseModel):
    id: str
    node_type: str
    interruptible: bool
    state: str
    launched_at: float
    ready_at: Optional[float]
    terminated_at: Optional[float]
    current_team: Optional[str]
    free_gpus: int
    total_gpus: int
    job_ids: list[str]

    @staticmethod
    def from_node(node: Node) -> "NodeResponse":
        return NodeResponse(
            id=node.id, node_type=node.node_type, interruptible=node.interruptible,
            state=node.state.value, launched_at=node.launched_at,
            ready_at=node.ready_at, terminated_at=node.terminated_at,
            current_team=node.current_team, free_gpus=node.free_gpus,
            total_gpus=node.total_gpus, job_ids=sorted(node.job_ids),
        )


class AdvanceTimeRequest(BaseModel):
    seconds: float = Field(..., gt=0)


def create_app(broker: JobBroker) -> FastAPI:
    app = FastAPI(title="Shared GPU Job Broker", version="0.1.0")

    @app.get("/healthz")
    def healthz():
        return {"ok": True, "sim_time": broker.clock.now()}

    @app.post("/jobs", response_model=JobResponse)
    def submit_job(req: SubmitJobRequest):
        broker.tick()
        try:
            job = broker.submit_job(
                client_key=req.client_key, team=req.team, gpus=req.gpus,
                estimated_minutes=req.estimated_minutes, priority=req.priority,
            )
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e))
        return JobResponse.from_job(job)

    @app.get("/jobs/{job_id}", response_model=JobResponse)
    def get_job(job_id: str):
        broker.tick()
        try:
            job = broker.get_job(job_id)
        except JobNotFound:
            raise HTTPException(status_code=404, detail="job not found")
        return JobResponse.from_job(job)

    @app.post("/jobs/{job_id}/cancel", response_model=JobResponse)
    def cancel_job(job_id: str):
        broker.tick()
        try:
            job = broker.cancel_job(job_id)
        except JobNotFound:
            raise HTTPException(status_code=404, detail="job not found")
        return JobResponse.from_job(job)

    @app.get("/jobs", response_model=list[JobResponse])
    def list_jobs(team: Optional[str] = None, state: Optional[str] = None):
        broker.tick()
        jobs = broker.list_jobs()
        if team:
            jobs = [j for j in jobs if j.team == team]
        if state:
            jobs = [j for j in jobs if j.state.value == state]
        return [JobResponse.from_job(j) for j in jobs]

    @app.get("/queue", response_model=list[JobResponse])
    def list_queue():
        broker.tick()
        return [JobResponse.from_job(j) for j in broker.list_queue()]

    @app.get("/nodes", response_model=list[NodeResponse])
    def list_nodes():
        broker.tick()
        return [NodeResponse.from_node(n) for n in broker.list_nodes()]

    @app.get("/cost")
    def cost_report(
        start: float = Query(..., description="window start, simulated epoch seconds"),
        end: float = Query(..., description="window end, simulated epoch seconds"),
    ):
        broker.tick()
        return broker.cost_report(start, end)

    @app.post("/admin/advance_time")
    def advance_time(req: AdvanceTimeRequest):
        """Jump the simulated clock forward without waiting -- useful for
        a live demo, since nodes otherwise take several real minutes to
        become ready. Works in both manual and wall-clock-tracking mode.
        """
        target = broker.clock.now() + req.seconds
        broker.tick(until=target)
        return {"sim_time": broker.clock.now()}

    return app


def start_heartbeat(broker: JobBroker, interval_s: float = 1.0) -> "threading.Thread":
    """Background thread that ticks the clock roughly once a second in
    live (wall-clock) mode, so scheduled events (node-ready, idle reaper,
    ...) fire close to when they're due even with no incoming requests.
    This is a lightweight periodic heartbeat, not a sleep standing in for
    a multi-minute simulated delay -- see broker/clock.py's module
    docstring.
    """
    import threading

    stop = threading.Event()

    def loop():
        while not stop.is_set():
            broker.tick()
            time.sleep(interval_s)

    t = threading.Thread(target=loop, daemon=True)
    t.start()
    t.stop_event = stop  # type: ignore[attr-defined]
    return t
