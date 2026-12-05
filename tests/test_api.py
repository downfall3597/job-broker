from fastapi.testclient import TestClient

from broker.api import create_app


def make_client(broker):
    return TestClient(create_app(broker))


def test_submit_get_cancel_roundtrip(broker):
    client = make_client(broker)

    r = client.post("/jobs", json={
        "client_key": "k1", "team": "vision", "gpus": 1,
        "estimated_minutes": 10, "priority": "normal",
    })
    assert r.status_code == 200
    job = r.json()
    assert job["team"] == "vision"
    job_id = job["id"]

    r2 = client.get(f"/jobs/{job_id}")
    assert r2.status_code == 200
    assert r2.json()["id"] == job_id

    r3 = client.post(f"/jobs/{job_id}/cancel")
    assert r3.status_code == 200
    assert r3.json()["state"] in ("cancelled",)


def test_submit_is_idempotent_over_http(broker):
    client = make_client(broker)
    body = {"client_key": "same", "team": "vision", "gpus": 1,
            "estimated_minutes": 10, "priority": "normal"}
    r1 = client.post("/jobs", json=body)
    r2 = client.post("/jobs", json=body)
    assert r1.json()["id"] == r2.json()["id"]


def test_get_unknown_job_is_404(broker):
    client = make_client(broker)
    r = client.get("/jobs/does-not-exist")
    assert r.status_code == 404


def test_invalid_gpu_count_is_422(broker):
    client = make_client(broker)
    r = client.post("/jobs", json={
        "client_key": "bad", "team": "vision", "gpus": 3,
        "estimated_minutes": 10, "priority": "normal",
    })
    assert r.status_code == 422


def test_queue_and_nodes_endpoints(broker):
    client = make_client(broker)
    client.post("/jobs", json={"client_key": "k1", "team": "vision", "gpus": 1,
                                "estimated_minutes": 10, "priority": "normal"})
    nodes = client.get("/nodes").json()
    assert len(nodes) == 1
    assert nodes[0]["node_type"] == "gpu-s"


def test_advance_time_and_cost_report(broker):
    client = make_client(broker)
    client.post("/jobs", json={"client_key": "k1", "team": "vision", "gpus": 1,
                                "estimated_minutes": 1, "priority": "normal"})
    client.post("/admin/advance_time", json={"seconds": 2000})
    r = client.get("/cost", params={"start": 0, "end": 2000})
    assert r.status_code == 200
    body = r.json()
    assert body["teams"]["vision"]["cost"] > 0
