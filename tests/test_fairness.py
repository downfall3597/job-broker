"""Fairness policy (DESIGN.md §5): within a priority tier, teams that
have consumed less in the rolling window go first -- not plain FIFO."""


def test_lightly_used_team_jumps_ahead_of_heavy_team_at_same_priority(broker):
    # "heavy" runs a long job first and keeps consuming GPU-hours.
    heavy_job = broker.submit_job("h1", "heavy", 1, 600, "normal")
    broker.tick(until=600)  # heavy_job now running, accruing consumption

    # Saturate remaining capacity so new jobs must wait in the queue.
    for i in range(9):
        broker.submit_job(f"filler-{i}", f"filler-team-{i}", 8, 1000, "normal")

    # Now both heavy and light submit a job at the same instant/priority,
    # with heavy already having accrued GPU-hours and light having none.
    heavy_second = broker.submit_job("h2", "heavy", 1, 10, "normal")
    light_first = broker.submit_job("l1", "light", 1, 10, "normal")

    order = [j.id for j in broker._queue_order(broker.clock.now())]
    assert order.index(light_first.id) < order.index(heavy_second.id)


def test_priority_still_beats_fairness(broker):
    for i in range(10):
        broker.submit_job(f"filler-{i}", f"filler-team-{i}", 8, 1000, "normal")
    low_from_unused_team = broker.submit_job("low1", "idle-team", 1, 10, "low")
    high_from_busy_team = broker.submit_job("high1", "filler-team-0", 1, 10, "high")
    order = [j.id for j in broker._queue_order(broker.clock.now())]
    assert order.index(high_from_busy_team.id) < order.index(low_from_unused_team.id)


def test_consumption_outside_the_fairness_window_does_not_count(make_broker, db_path):
    b = make_broker(path=db_path, fairness_window_hours=1.0)
    job = b.submit_job("h1", "heavy", 1, 1, "normal")  # 1-minute job
    b.tick(until=600)   # node ready, job runs and finishes quickly
    assert b.get_job(job.id).ended_at is not None
    # Run far enough that the job's (finished) usage falls outside the
    # 1-hour fairness window.
    b.tick(until=600 + 2 * 3600)
    score = b._team_recent_gpu_hours("heavy", b.clock.now())
    assert score == 0.0
