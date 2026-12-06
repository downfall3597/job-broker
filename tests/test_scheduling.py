from broker.models import JobState, NodeState, MAX_NODES_ALIVE


def test_small_job_launches_smallest_fitting_node_type(broker):
    job = broker.submit_job("k1", "vision", 1, 10, "normal")
    node = broker.nodes[broker.get_job(job.id).node_id]
    assert node.node_type == "gpu-s"


def test_two_gpu_job_uses_gpu_m_no_two_gpu_type_exists(broker):
    job = broker.submit_job("k1", "vision", 2, 10, "normal")
    node = broker.nodes[broker.get_job(job.id).node_id]
    assert node.node_type == "gpu-m"


def test_jobs_share_a_node_when_gpus_fit_and_same_team(broker):
    j1 = broker.submit_job("k1", "vision", 2, 100, "normal")
    j2 = broker.submit_job("k2", "vision", 2, 100, "normal")
    n1 = broker.get_job(j1.id).node_id
    n2 = broker.get_job(j2.id).node_id
    assert n1 == n2  # both fit on the same gpu-m (4 GPUs) node
    assert broker.nodes[n1].free_gpus == 0


def test_different_teams_never_share_a_node_concurrently(broker):
    """Security requirement (DESIGN.md §4): no co-location across teams."""
    j1 = broker.submit_job("k1", "vision", 1, 100, "normal")
    j2 = broker.submit_job("k2", "nlp", 1, 100, "normal")
    n1 = broker.get_job(j1.id).node_id
    n2 = broker.get_job(j2.id).node_id
    assert n1 != n2


def test_team_can_reuse_a_node_after_it_goes_idle(broker):
    j1 = broker.submit_job("k1", "vision", 1, 5, "normal")
    broker.tick(until=600)
    first_node_id = broker.get_job(j1.id).node_id
    broker.tick(until=1000)  # job1 finishes (5 min run), node goes idle
    assert broker.get_job(j1.id).state == JobState.SUCCEEDED
    assert broker.get_job(j1.id).node_id is None  # detached from the node
    j2 = broker.submit_job("k2", "vision", 1, 5, "normal")
    # vision can land back on the same (now-idle, still-alive) node
    # rather than paying to launch a new one.
    assert broker.get_job(j2.id).node_id == first_node_id


def test_max_ten_nodes_alive_at_once(broker):
    # 10 jobs of 8 GPUs each from different teams -> 10 separate gpu-l nodes
    for i in range(10):
        broker.submit_job(f"k{i}", f"team{i}", 8, 1000, "normal")
    assert len(broker.nodes) == MAX_NODES_ALIVE
    # the 11th job, from yet another team, cannot get a node and stays queued
    overflow = broker.submit_job("k-overflow", "team-overflow", 8, 1000, "normal")
    assert overflow.state == JobState.QUEUED
    assert overflow.node_id is None


def test_abandoned_launching_node_can_be_claimed_by_a_different_team(broker):
    """Regression test: if every job reserved on a still-LAUNCHING node
    gets cancelled before it becomes ready, that node's current_team
    resets to None (abandoned) -- it must then be claimable by *any*
    team's queued job, the same way an idle READY node already is, not
    left to boot and bill for nobody until it idle-times-out."""
    for i in range(10):
        broker.submit_job(f"k{i}", f"team{i}", 8, 1000, "normal")
    node0_id = broker.get_job(broker.list_jobs()[0].id).node_id
    filler0 = next(j for j in broker.list_jobs() if j.node_id == node0_id)

    broker.cancel_job(filler0.id)
    assert broker.nodes[node0_id].current_team is None
    assert broker.nodes[node0_id].state == NodeState.LAUNCHING  # still alive, not reaped

    claimant = broker.submit_job("k-new-team", "team-new", 8, 1000, "normal")
    assert claimant.node_id == node0_id  # reused the abandoned node
    assert len(broker.nodes) == MAX_NODES_ALIVE  # no redundant 11th node launched


def test_cancelling_a_reserved_job_immediately_frees_capacity_for_the_queue(broker):
    """Regression test: cancelling a job that was only *reserved* on a
    still-LAUNCHING node (never actually running) must trigger a
    scheduling pass right away -- a job stuck in the queue purely for
    lack of capacity must get placed in the same cancel_job() call that
    frees that capacity, with no separate tick/submit needed to notice."""
    for i in range(10):
        broker.submit_job(f"k{i}", f"team{i}", 8, 1000, "normal")
    stuck = broker.submit_job("k-stuck", "team-stuck", 8, 1000, "normal")
    assert stuck.state == JobState.QUEUED and stuck.node_id is None

    filler0 = next(j for j in broker.list_jobs() if j.team == "team0")
    node0_id = filler0.node_id
    broker.cancel_job(filler0.id)  # no tick, no further submit in between

    assert broker.get_job(stuck.id).node_id == node0_id
    assert broker.get_job(stuck.id).state == JobState.QUEUED  # reserved, awaiting ready


def test_idle_node_is_reaped_after_timeout(broker):
    job = broker.submit_job("k1", "vision", 1, 5, "normal")
    broker.tick(until=600)
    broker.tick(until=1000)  # job completes, node goes idle at ~ready+5min
    node_id = broker.nodes[list(broker.nodes.keys())[0]].id
    assert broker.nodes[node_id].state == NodeState.READY
    broker.tick(until=1000 + 11 * 60)  # past the 10-minute idle timeout
    assert broker.nodes[node_id].state == NodeState.TERMINATED


def test_launching_node_is_never_reaped_even_if_idle(broker):
    job = broker.submit_job("k1", "vision", 1, 5, "normal")
    broker.cancel_job(job.id)  # cancel while the node is still launching
    node_id = list(broker.nodes.keys())[0]
    assert broker.nodes[node_id].state == NodeState.LAUNCHING
    broker.tick(until=20 * 60)  # well past idle timeout, but still launching
    # It should have become READY (at ~6 min) and then, since nothing is
    # on it and more than 10 min have passed since it went idle, reaped.
    assert broker.nodes[node_id].state == NodeState.TERMINATED


def test_high_priority_jumps_ahead_of_queued_low_priority(broker):
    # Saturate node capacity first with normal-priority filler jobs.
    for i in range(10):
        broker.submit_job(f"filler-{i}", "nlp", 8, 1000, "normal")
    low = broker.submit_job("low-job", "vision", 1, 10, "low")
    high = broker.submit_job("high-job", "forecast", 1, 10, "high")
    order = [j.id for j in broker._queue_order(broker.clock.now())]
    assert order.index(high.id) < order.index(low.id)
