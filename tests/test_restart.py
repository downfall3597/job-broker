"""Restart safety (DESIGN.md §10): a fresh JobBroker loading the same
SQLite file must reconstruct identical job/node state and resume the
clock, with no events lost or re-fired incorrectly.
"""
from broker.models import JobState, NodeState


def test_restart_preserves_running_job_and_resumes_clock(make_broker, db_path):
    b1 = make_broker(path=db_path)
    job = b1.submit_job("k1", "vision", 1, 60, "normal")
    b1.tick(until=600)
    assert b1.get_job(job.id).state == JobState.RUNNING
    clock_time = b1.clock.now()

    b2 = make_broker(path=db_path)
    assert b2.clock.now() == clock_time
    restored = b2.get_job(job.id)
    assert restored.state == JobState.RUNNING
    assert restored.node_id is not None
    node = b2.nodes[restored.node_id]
    assert node.state == NodeState.READY


def test_restart_while_node_still_launching_does_not_strand_the_reserved_job(
    make_broker, db_path
):
    """Regression test: a job reserved on a node that is still LAUNCHING
    (not yet RUNNING) at restart must still start once that node becomes
    ready -- it must not be silently dropped (store._job_ids_on_node has
    to pick up 'queued but reserved here' jobs, not just 'running' ones)."""
    b1 = make_broker(path=db_path)
    job = b1.submit_job("k1", "vision", 1, 10, "normal")
    # Deliberately do NOT tick -- the node is still LAUNCHING and the job
    # is QUEUED-but-reserved on it when we "restart".
    assert b1.get_job(job.id).state == JobState.QUEUED
    node_id = b1.get_job(job.id).node_id
    assert node_id is not None
    assert b1.nodes[node_id].state == NodeState.LAUNCHING

    b2 = make_broker(path=db_path)
    assert b2.nodes[node_id].job_ids == {job.id}  # reservation must survive

    b2.tick(until=600)  # past the node's ready delay
    restored = b2.get_job(job.id)
    assert restored.state == JobState.RUNNING
    assert restored in b2.list_jobs()
    assert job.id not in [j.id for j in b2.list_queue()]  # correctly placed, not stuck

    b2.tick(until=600 + 10 * 60 + 1)  # past its 10-minute run
    assert b2.get_job(job.id).state == JobState.SUCCEEDED


def test_restart_still_completes_a_job_whose_deadline_already_passed(make_broker, db_path):
    """If the persisted sim_time is already past a running job's
    completion time -- e.g. the process died right after a tick that
    advanced the clock but before the next scheduling pass could land --
    reload must finish that job immediately rather than leaving it stuck
    RUNNING forever with no event left to fire it."""
    b1 = make_broker(path=db_path)
    job = b1.submit_job("k1", "vision", 1, 10, "normal")
    b1.tick(until=600)  # job now running, due to complete at started_at+600
    assert b1.get_job(job.id).state == JobState.RUNNING

    # Force the persisted clock far past the job's due time without ever
    # draining that event, simulating a crash after the clock advanced.
    forced_time = b1.clock.now() + 10_000
    b1.store.set_meta("sim_time", repr(forced_time))

    b2 = make_broker(path=db_path)
    assert b2.clock.now() == forced_time
    assert b2.get_job(job.id).state == JobState.SUCCEEDED


def test_restart_preserves_cost_history(make_broker, db_path):
    b1 = make_broker(path=db_path)
    b1.submit_job("k1", "vision", 1, 10, "normal")
    b1.tick(until=2000)
    report1 = b1.cost_report(0, 2000)

    b2 = make_broker(path=db_path)
    report2 = b2.cost_report(0, 2000)
    assert report1 == report2


def test_restart_does_not_duplicate_jobs_or_nodes(make_broker, db_path):
    b1 = make_broker(path=db_path)
    for i in range(3):
        b1.submit_job(f"k{i}", "vision", 1, 10, "normal")
    b1.tick(until=600)
    jobs_before = len(b1.list_jobs())
    nodes_before = len(b1.list_nodes())

    b2 = make_broker(path=db_path)
    assert len(b2.list_jobs()) == jobs_before
    assert len(b2.list_nodes()) == nodes_before
