from broker.models import JobState


def test_submit_returns_job_id(broker):
    job = broker.submit_job("k1", "vision", 1, 10, "normal")
    assert job.id
    assert job.team == "vision"
    assert job.state in (JobState.QUEUED, JobState.RUNNING)


def test_idempotent_submission_same_key(broker):
    j1 = broker.submit_job("same-key", "vision", 1, 10, "normal")
    j2 = broker.submit_job("same-key", "vision", 1, 10, "normal")
    assert j1.id == j2.id
    assert len(broker.list_jobs()) == 1


def test_idempotent_submission_ignores_changed_payload(broker):
    """First write wins: resubmitting the same key with different fields
    returns the original job rather than mutating it (DESIGN.md §2)."""
    j1 = broker.submit_job("same-key", "vision", 1, 10, "normal")
    j2 = broker.submit_job("same-key", "nlp", 8, 999, "high")
    assert j1.id == j2.id
    assert broker.get_job(j1.id).team == "vision"
    assert broker.get_job(j1.id).gpus == 1


def test_invalid_gpu_count_rejected(broker):
    import pytest
    with pytest.raises(ValueError):
        broker.submit_job("bad", "vision", 3, 10, "normal")


def test_cancel_queued_job(broker):
    # Fill up all 10 node slots first with gpu-l jobs so the next job
    # cannot be placed and stays genuinely queued.
    for i in range(10):
        broker.submit_job(f"filler-{i}", "nlp", 8, 999, "normal")
    job = broker.submit_job("to-cancel", "vision", 1, 10, "normal")
    assert job.state == JobState.QUEUED
    assert job.node_id is None
    cancelled = broker.cancel_job(job.id)
    assert cancelled.state == JobState.CANCELLED
    assert cancelled.ended_at is not None


def test_cancel_running_job_frees_node(broker):
    job = broker.submit_job("k1", "vision", 1, 60, "normal")
    broker.tick(until=600)  # past the 6-minute ready delay
    assert broker.get_job(job.id).state == JobState.RUNNING
    node_id = broker.get_job(job.id).node_id
    broker.cancel_job(job.id)
    assert broker.get_job(job.id).state == JobState.CANCELLED
    node = broker.nodes[node_id]
    assert job.id not in node.job_ids
    assert node.free_gpus == node.total_gpus


def test_cancel_is_idempotent_on_terminal_job(broker):
    job = broker.submit_job("k1", "vision", 1, 10, "normal")
    broker.tick(until=600)
    broker.tick(until=1300)  # let it finish (10 min run)
    finished = broker.get_job(job.id)
    assert finished.state == JobState.SUCCEEDED
    again = broker.cancel_job(job.id)
    assert again.state == JobState.SUCCEEDED  # cancel after terminal is a no-op
