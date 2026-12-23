from fastapi.testclient import TestClient
from app.main import app, run_model

client = TestClient(app)


def test_health():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_predict_valid_baseline():
    res = client.post(
        "/predict",
        json={"ticket_id": "T-1", "text": "Refund my order please", "version": "v1.0.0"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["category"] == "billing"
    assert body["version"] == "v1.0.0"
    assert body["request_id"]


def test_predict_invalid_payload():
    res = client.post(
        "/predict",
        json={"ticket_id": "", "text": "x", "version": "bad-version"},
    )
    assert res.status_code == 422


def test_predict_unsupported_version():
    res = client.post(
        "/predict",
        json={"ticket_id": "T-2", "text": "Driver is late", "version": "v9.9.9"},
    )
    assert res.status_code == 400


def test_candidate_regression_detected():
    baseline_cat, _ = run_model("Burger and fries are missing from bag", "v1.0.0")
    candidate_cat, _ = run_model("Burger and fries are missing from bag", "v1.1.0")
    assert candidate_cat == "general"
    assert candidate_cat == baseline_cat