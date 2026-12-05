import pytest

from broker.models import UNATTRIBUTED_TEAM


def test_cost_is_charged_for_the_10_minute_minimum_even_for_a_short_job(broker):
    job = broker.submit_job("k1", "vision", 1, 1, "normal")  # 1-minute job
    broker.tick(until=400)   # node ready + job done well inside 10 minutes
    broker.tick(until=500)   # terminate right away (still before idle reap)
    node = next(iter(broker.nodes.values()))
    # Force-close the node's lifetime at t=500 to isolate the minimum-
    # billing rule from the idle-reaper timing.
    broker._terminate_node(node, 500.0, node.state, requeue=False)
    report = broker.cost_report(0, 500)
    expected_cost = 600 * node.price_per_second()  # 10-minute minimum, not 500s
    assert report["teams"]["vision"]["cost"] == pytest.approx(expected_cost, rel=1e-6)


def test_idle_time_after_a_team_used_the_node_is_billed_to_that_team(broker):
    job = broker.submit_job("k1", "vision", 1, 1, "normal")
    broker.tick(until=600)
    broker.tick(until=5000)  # job finishes, node idles, reaper kills it
    report = broker.cost_report(0, 5000)
    assert "vision" in report["teams"]
    assert UNATTRIBUTED_TEAM not in report["teams"]
    node = next(iter(broker.nodes.values()))
    expected_cost = max(600, node.terminated_at - node.launched_at) * node.price_per_second()
    assert report["teams"]["vision"]["cost"] == pytest.approx(expected_cost, rel=1e-6)


def test_gpu_hours_scale_with_requested_gpus_not_node_size(broker):
    job = broker.submit_job("k1", "vision", 2, 60, "normal")  # on a 4-GPU node
    broker.tick(until=600)
    broker.tick(until=600 + 3600)  # run for exactly 1 hour
    report = broker.cost_report(0, 600 + 3600)
    # 2 GPUs requested for ~1 hour -> ~2 GPU-hours, independent of the
    # node having 4 GPUs total.
    assert report["teams"]["vision"]["gpu_hours"] == pytest.approx(2.0, rel=0.05)


def test_cost_window_clips_to_the_requested_range(broker):
    job = broker.submit_job("k1", "vision", 1, 120, "normal")
    broker.tick(until=600)
    broker.tick(until=600 + 7200)
    full = broker.cost_report(0, 600 + 7200)
    narrow = broker.cost_report(0, 650)  # only a sliver of the run
    assert narrow["teams"]["vision"]["cost"] < full["teams"]["vision"]["cost"]
