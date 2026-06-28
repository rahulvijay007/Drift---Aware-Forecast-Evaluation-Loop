import json
import pytest

from drift_eval.serving.app import create_app
from drift_eval.config.settings import Settings


def _make_observations(n=170):
    return [
        {
            "datetime": f"2018-01-01T{i % 24:02d}:00:00Z",
            "MW": 10000.0 + i * 10,
        }
        for i in range(n)
    ]


@pytest.fixture
def client(mock_model_loader):
    settings = Settings(
        data_raw_dir="data/raw",
        data_interim_dir="data/interim",
        data_processed_dir="data/processed",
        data_baselines_dir="data/baselines",
    )
    app = create_app(settings=settings, model_loader=mock_model_loader)
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def test_health_returns_200(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True


def test_predict_with_valid_payload_returns_200(client):
    payload = {
        "observations": _make_observations(170),
        "model_name": "EnergyLSTM",
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    data = resp.get_json()
    assert "forecast_mw" in data
    assert len(data["forecast_mw"]) == 24


def test_predict_with_short_payload_returns_422(client, mock_model_loader):
    # Pydantic validation should reject payloads with < 168 observations
    payload = {
        "observations": _make_observations(10),  # too few
        "model_name": "EnergyLSTM",
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422


def test_predict_response_contains_required_fields(client):
    payload = {"observations": _make_observations(170)}
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    data = resp.get_json()
    for field in ["forecast_mw", "horizon_timestamps", "model_name", "inference_latency_ms", "drift_status"]:
        assert field in data, f"Missing field: {field}"
