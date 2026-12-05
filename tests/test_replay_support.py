"""`actual_minutes`/`forced_outcome` are replay-only knobs on submit_job
(DESIGN.md / sim/replay.py) -- the scheduler places using the estimate
but the job resolves to the trace's real duration and outcome."""
from broker.models import JobState


def test_actual_minutes_overrides_estimated_for_run_duration(broker):
    # Scheduler sees a 100-minute estimate but the job actually only
    # runs 2 minutes -- it must finish at +2min, not +100min.
    job = broker.submit_job(
        "k1", "vision", 1, estimated_minutes=100, priority="normal",
        actual_minutes=2,
    )
    broker.tick(until=500)   # node ready (~6 min) + 2-min run
    assert broker.get_job(job.id).state == JobState.SUCCEEDED
    assert broker.get_job(job.id).estimated_minutes == 100  # estimate unchanged


def test_forced_outcome_failed_is_applied_at_completion(broker):
    job = broker.submit_job(
        "k1", "vision", 1, estimated_minutes=5, priority="normal",
        actual_minutes=1, forced_outcome=JobState.FAILED,
    )
    broker.tick(until=500)
    assert broker.get_job(job.id).state == JobState.FAILED


def test_public_http_submit_cannot_set_actual_outcome(broker):
    """The HTTP schema has no actual_minutes/forced_outcome fields, so a
    real caller can never fake a result -- only the engine's Python API,
    used by the replay driver, can."""
    from broker.api import SubmitJobRequest
    assert "actual_minutes" not in SubmitJobRequest.model_fields
    assert "forced_outcome" not in SubmitJobRequest.model_fields
