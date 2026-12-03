"""Unit tests for the customer-risk model, drift monitor, and models API."""

import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.routes.models import router as models_router
from app.api.validation import install_validation_error_handler
from app.core.config import settings
from app.tools import predictive_ml
from app.tools.registry import get_registered_tools


EMPTY_DRIFT = {
    "score": 0.0,
    "p_value": 1.0,
    "features": {},
    "window_size": 0,
    "computed_at": None,
    "status": "insufficient_samples",
    "insufficient_data": True,
}


def sample_features():
    return {
        "tenure_months": 8,
        "monthly_charges": 110.5,
        "total_charges": 884.0,
        "support_calls": 5,
        "payment_delay_days": 14.0,
        "contract_type": 0,
        "usage_growth": -0.12,
        "num_services": 2,
    }


def make_client():
    app = FastAPI()
    install_validation_error_handler(app)
    app.include_router(models_router)
    return TestClient(app)


@pytest.fixture(autouse=True)
def isolated_model(tmp_path, monkeypatch):
    """Keep each test on its own artifact, drift state, and admin config."""
    monkeypatch.setattr(
        predictive_ml,
        "MODEL_ARTIFACT_PATH",
        tmp_path / "churn_risk_model.pkl",
    )
    monkeypatch.setattr(predictive_ml, "DRIFT_MIN_SAMPLES", 2)
    monkeypatch.setattr(settings, "MODEL_ADMIN_TOKEN", None)

    with predictive_ml._lock:
        predictive_ml._bundle = None
        predictive_ml._drift_window.clear()
        predictive_ml._latest_drift = dict(EMPTY_DRIFT)

    yield

    with predictive_ml._lock:
        predictive_ml._bundle = None
        predictive_ml._drift_window.clear()
        predictive_ml._latest_drift = dict(EMPTY_DRIFT)


def test_initialize_model_trains_and_persists_artifact():
    health = predictive_ml.initialize_model()

    assert health["model_version"] == 1
    assert 0.0 <= health["accuracy"] <= 1.0
    assert 0.0 <= health["f1_score"] <= 1.0
    assert health["feature_count"] == len(predictive_ml.FEATURE_NAMES)
    assert health["training_samples"] == 1200
    assert health["drift_status"] == "insufficient_samples"
    assert health["drift_insufficient_data"] is True
    assert predictive_ml.MODEL_ARTIFACT_PATH.exists()


def test_predict_risk_waits_for_minimum_drift_samples():
    first = predictive_ml.predict_risk(sample_features())
    assert first["drift_window_size"] == 1
    assert first["drift_score"] == 0.0
    assert first["drift_status"] == "insufficient_samples"
    assert first["drift_insufficient_data"] is True
    assert first["feature_drift"] == {}

    second = predictive_ml.predict_risk(sample_features())
    assert second["drift_window_size"] == 2
    assert 0.0 <= second["drift_score"] <= 1.0
    assert 0.0 <= second["drift_p_value"] <= 1.0
    assert second["drift_status"] in {"no_drift_detected", "drift_detected"}
    assert second["drift_insufficient_data"] is False
    assert set(second["feature_drift"]) == set(predictive_ml.FEATURE_NAMES)


def test_feature_drift_stats_are_complete():
    predictive_ml.predict_risk(sample_features())
    second = predictive_ml.predict_risk(sample_features())

    for feature, stat in second["feature_drift"].items():
        assert stat["feature"] == feature
        assert 0.0 <= stat["statistic"] <= 1.0
        assert 0.0 <= stat["p_value"] <= 1.0
        assert isinstance(stat["baseline_mean"], float)
        assert isinstance(stat["current_mean"], float)
        assert isinstance(stat["drift_detected"], bool)


def test_retrain_increments_version_and_resets_drift():
    predictive_ml.initialize_model()
    predictive_ml.predict_risk(sample_features())
    predictive_ml.predict_risk(sample_features())

    retrained = predictive_ml.retrain_model()

    assert retrained["model_version"] == 2
    assert retrained["retrained"] is True
    assert retrained["latest_drift_score"] == 0.0
    assert retrained["drift_window_size"] == 0
    assert retrained["drift_status"] == "insufficient_samples"
    assert retrained["drift_insufficient_data"] is True


def test_models_health_and_predict_api_responses():
    client = make_client()

    health_response = client.get("/models/health")
    assert health_response.status_code == 200
    health = health_response.json()
    assert health["model_version"] == 1
    assert health["feature_count"] == len(predictive_ml.FEATURE_NAMES)
    assert health["drift_min_samples"] == 2
    assert health["retrain_enabled"] is False
    assert health["drift_status"] == "insufficient_samples"
    assert health["latest_feature_drift"] == {}

    first = client.post("/models/predict", json=sample_features())
    assert first.status_code == 200
    first_body = first.json()
    assert 0.0 <= first_body["risk_score"] <= 1.0
    assert first_body["churn_probability"] == first_body["risk_score"]
    assert first_body["risk_label"] in {"high", "low"}
    assert first_body["threshold"] == predictive_ml.RISK_THRESHOLD
    assert first_body["model_version"] == 1
    assert first_body["drift_status"] == "insufficient_samples"
    assert first_body["drift_insufficient_data"] is True
    assert first_body["feature_drift"] == {}

    second = client.post("/models/predict", json=sample_features())
    assert second.status_code == 200
    second_body = second.json()
    assert second_body["drift_window_size"] == 2
    assert second_body["drift_status"] in {"no_drift_detected", "drift_detected"}
    assert second_body["drift_insufficient_data"] is False
    assert set(second_body["feature_drift"]) == set(predictive_ml.FEATURE_NAMES)

    refreshed = client.get("/models/health").json()
    assert refreshed["drift_window_size"] == 2
    assert refreshed["drift_status"] in {"no_drift_detected", "drift_detected"}
    assert set(refreshed["latest_feature_drift"]) == set(predictive_ml.FEATURE_NAMES)


@pytest.mark.parametrize(
    "field,value",
    [
        ("tenure_months", float("nan")),
        ("monthly_charges", float("inf")),
        ("total_charges", -1),
        ("support_calls", 1.5),
        ("payment_delay_days", float("-inf")),
        ("contract_type", 3),
        ("usage_growth", float("nan")),
        ("num_services", -1),
    ],
)
def test_predict_api_rejects_invalid_feature_values(field, value):
    client = make_client()
    payload = sample_features()
    payload[field] = value

    response = client.post(
        "/models/predict",
        content=json.dumps(payload, allow_nan=True),
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 422


def test_predict_api_rejects_missing_and_extra_fields():
    client = make_client()

    missing = sample_features()
    del missing["num_services"]
    assert client.post("/models/predict", json=missing).status_code == 422

    extra = sample_features()
    extra["not_a_feature"] = 1
    assert client.post("/models/predict", json=extra).status_code == 422


def test_retrain_is_disabled_when_admin_token_is_not_configured():
    client = make_client()

    response = client.post("/models/retrain")

    assert response.status_code == 403
    assert "disabled" in response.json()["detail"].lower()


def test_retrain_requires_matching_admin_token(monkeypatch):
    monkeypatch.setattr(settings, "MODEL_ADMIN_TOKEN", "test-admin-token")
    client = make_client()

    missing = client.post("/models/retrain")
    assert missing.status_code == 401
    assert missing.headers["www-authenticate"] == "Bearer"

    wrong = client.post(
        "/models/retrain",
        headers={"Authorization": "Bearer wrong-token"},
    )
    assert wrong.status_code == 401

    health = client.get("/models/health").json()
    assert health["retrain_enabled"] is True

    authorized = client.post(
        "/models/retrain",
        headers={"Authorization": "Bearer test-admin-token"},
    )
    assert authorized.status_code == 200
    body = authorized.json()
    assert body["retrained"] is True
    assert body["model_version"] == 2
    assert body["retrain_enabled"] is True


def test_predict_risk_tool_is_registered_for_data_analysis():
    tools = {tool["name"]: tool for tool in get_registered_tools()}

    assert "predict_risk" in tools
    assert tools["predict_risk"]["allowed_specialists"] == ["data_analysis"]
