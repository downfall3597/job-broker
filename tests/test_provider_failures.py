"""Provider failure handling: CapacityUnavailable cooldown (DESIGN.md
§3), never-ready nodes (§9), and interruptible reclaim (§7)."""
import random

from broker.models import JobState, NodeState
from broker.provider import CapacityUnavailable, FakeCloudProvider, LaunchOutcome


class AlwaysCapacityUnavailable(FakeCloudProvider):
    def launch(self, node_type):
        raise CapacityUnavailable(node_type)

    def reclaim_roll(self, elapsed_hours):
        return False


class AlwaysNeverReady(FakeCloudProvider):
    def launch(self, node_type):
        return LaunchOutcome(
            never_ready=True, ready_delay_seconds=0,
            never_ready_timeout_seconds=15 * 60.0,
        )

    def reclaim_roll(self, elapsed_hours):
        return False


class AlwaysReclaim(FakeCloudProvider):
    def launch(self, node_type):
        return LaunchOutcome(
            never_ready=False, ready_delay_seconds=6 * 60.0,
            never_ready_timeout_seconds=15 * 60.0,
        )

    def reclaim_roll(self, elapsed_hours):
        return True


def test_capacity_unavailable_keeps_job_queued_not_errored(make_broker, db_path):
    b = make_broker(path=db_path, provider_cls=AlwaysCapacityUnavailable)
    job = b.submit_job("k1", "vision", 1, 10, "normal")
    assert job.state == JobState.QUEUED
    assert job.node_id is None
    assert len(b.nodes) == 0  # no node was ever created


def test_capacity_cooldown_expires_and_retry_succeeds(make_broker, db_path):
    seq = [CapacityUnavailable("gpu-s")]

    class FlakyThenOk(FakeCloudProvider):
        calls = 0

        def launch(self, node_type):
            FlakyThenOk.calls += 1
            if FlakyThenOk.calls == 1:
                raise CapacityUnavailable(node_type)
            return LaunchOutcome(False, 360.0, 900.0)

        def reclaim_roll(self, elapsed_hours):
            return False

    b = make_broker(path=db_path, provider_cls=FlakyThenOk)
    job = b.submit_job("k1", "vision", 1, 10, "normal")
    assert job.state == JobState.QUEUED  # first attempt failed, in cooldown

    b.tick(until=61)  # still inside the 2-minute cooldown
    assert b.get_job(job.id).node_id is None

    b.tick(until=130)  # past the 2-minute cooldown -> retry happens
    assert b.get_job(job.id).node_id is not None


def test_never_ready_node_requeues_its_job_and_bills_15_minutes(make_broker, db_path):
    b = make_broker(path=db_path, provider_cls=AlwaysNeverReady)
    job = b.submit_job("k1", "vision", 1, 10, "normal")
    first_node_id = b.get_job(job.id).node_id
    assert first_node_id is not None

    b.tick(until=15 * 60 + 1)
    node = b.nodes[first_node_id]
    assert node.state == NodeState.FAILED_TO_START
    assert node.terminated_at - node.launched_at == 15 * 60

    job_after = b.get_job(job.id)
    assert job_after.restart_count == 1
    # Every launch attempt fails the same way, so it keeps bouncing
    # between QUEUED and a new doomed node rather than being lost.
    assert job_after.state == JobState.QUEUED
    assert job_after.node_id != first_node_id  # already moved on to a new attempt


def test_interruptible_node_reclaim_requeues_running_job(make_broker, db_path):
    b = make_broker(path=db_path, provider_cls=AlwaysReclaim)
    job = b.submit_job("k1", "vision", 1, 600, "low")  # low -> interruptible
    b.tick(until=400)
    assert b.get_job(job.id).state == JobState.RUNNING
    node_id = b.get_job(job.id).node_id
    assert b.nodes[node_id].interruptible is True

    # The reclaim sweep runs every 5 sim-minutes and this provider always
    # says "yes, reclaim it" -> expect a reclaim notice within one sweep,
    # then actual termination 2 minutes later.
    b.tick(until=400 + 5 * 60 + 1)
    assert b.nodes[node_id].reclaim_pending is True

    b.tick(until=400 + 5 * 60 + 2 * 60 + 1)
    assert b.nodes[node_id].state == NodeState.TERMINATED
    requeued = b.get_job(job.id)
    assert requeued.restart_count == 1
    assert requeued.state in (JobState.QUEUED, JobState.RUNNING)  # re-placed, not lost
