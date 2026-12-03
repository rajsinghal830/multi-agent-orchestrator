"""Unit tests for the real-data ML pipeline, registry, API, and drift isolation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.routes import models as models_routes
from app.api.validation import install_validation_error_handler
from app.core.config import settings
from app.ml import dataset as ml_dataset
from app.ml import drift as ml_drift
from app.ml import inference
from app.ml import model_registry
from app.ml import preprocessing
from app.ml import training
from app.ml.evaluation import (
    binary_classification_metrics,
    calibration_report,
    select_threshold,
)
from app.tools import predictive_ml

TEST_TOKEN = "unit-test-admin-token"


@pytest.fixture(autouse=True)
def isolated_synthetic_model(tmp_path, monkeypatch):
    """Keep the synthetic demo model out of the repo during tests."""
    monkeypatch.setattr(predictive_ml, "MODEL_ARTIFACT_PATH", tmp_path / "synthetic.pkl")
    monkeypatch.setattr(settings, "MODEL_ADMIN_TOKEN", None)
    predictive_ml._bundle = None
    predictive_ml._drift_window.clear()
    predictive_ml._reset_drift_state()
    yield
    predictive_ml._bundle = None
    predictive_ml._drift_window.clear()
    predictive_ml._reset_drift_state()


@pytest.fixture(scope="module")
def trained_registry(tmp_path_factory):
    """Train all five algorithms once on a small stratified sample."""
    registry_dir = tmp_path_factory.mktemp("real-model-registry")
    model_registry.configure_registry_dir(registry_dir)
    ml_drift.reset_all_drift()
    result = training.train_models(
        training.TrainingConfig(
            quick=True,
            max_rows=320,
            cv_folds=2,
            tune=False,
            n_jobs=2,
            activate=True,
        )
    )
    yield result
    model_registry.clear_artifact_cache()
    ml_drift.reset_all_drift()
    model_registry.configure_registry_dir(model_registry.DEFAULT_REGISTRY_DIR)


def _app() -> FastAPI:
    app = FastAPI()
    install_validation_error_handler(app)
    app.include_router(models_routes.router)
    return app


def _sample_features() -> dict:
    frame, _ = ml_dataset.load_dataset()
    return {name: frame.iloc[0][name].item() for name in ml_dataset.FEATURE_NAMES}


# ---------------------------------------------------------------------------
# Dataset and preprocessing
# ---------------------------------------------------------------------------


def test_dataset_loads_with_verified_provenance_and_no_missing_values():
    frame, metadata = ml_dataset.load_dataset()

    assert frame.shape == (metadata["rows"], metadata["columns"])
    assert metadata["rows"] == 2850
    assert metadata["raw_rows"] == 3150
    assert metadata["duplicates_removed"] == 300
    assert metadata["checksum_verified"] is True
    assert metadata["missing_values"] == {}
    assert metadata["target"] == "churn"
    assert set(metadata["class_distribution"]) >= {"0", "1", "total", "churn_rate"}
    assert metadata["license"] == "CC BY 4.0"
    assert metadata["doi"] == "10.24432/C5JW3Z"
    assert len(metadata["feature_schema"]) == 13


def test_dataset_missing_file_is_an_error_not_a_synthetic_fallback(tmp_path):
    with pytest.raises(ml_dataset.DatasetUnavailableError):
        ml_dataset.load_dataset(tmp_path / "does-not-exist.csv")


def test_dataset_rejects_invalid_target_values(tmp_path):
    frame, _ = ml_dataset.load_dataset()
    broken = frame.copy()
    broken.loc[broken.index[0], "churn"] = 7
    path = tmp_path / "broken.csv"
    broken.to_csv(path, index=False)

    with pytest.raises(ml_dataset.DatasetValidationError):
        ml_dataset.load_dataset(path)


def test_stratified_split_has_no_overlap_and_preserves_class_balance():
    frame, _ = ml_dataset.load_dataset()
    splits = preprocessing.split_dataset(frame, max_rows=300, random_state=11)
    summary = preprocessing.split_summary(splits)

    assert len(splits.X_train) + len(splits.X_validation) + len(splits.X_test) == 300
    assert summary["train"]["rows"] > 0
    assert summary["validation"]["rows"] > 0
    assert summary["test"]["rows"] > 0
    assert summary["train"]["churn_rate"] == pytest.approx(
        summary["train"]["churn"] / summary["train"]["rows"]
    )
    assert splits.X_train.columns.tolist() == ml_dataset.FEATURE_NAMES
    assert "churn" not in splits.X_train.columns


def test_preprocessing_fits_only_on_training_rows_and_handles_unseen_categories():
    frame, _ = ml_dataset.load_dataset()
    splits = preprocessing.split_dataset(frame, max_rows=240, random_state=3)
    preprocessor = preprocessing.build_preprocessor()
    transformer, train_matrix, (validation_matrix, test_matrix) = preprocessing.fit_transform_train(
        preprocessor, splits
    )

    assert train_matrix.shape[0] == len(splits.X_train)
    assert validation_matrix.shape[0] == len(splits.X_validation)
    assert test_matrix.shape[0] == len(splits.X_test)
    assert train_matrix.shape[1] == validation_matrix.shape[1] == test_matrix.shape[1]

    unseen = splits.X_validation.head(1).copy()
    unseen.loc[unseen.index[0], "tariff_plan"] = 99
    transformed = transformer.transform(unseen)
    assert transformed.shape[1] == train_matrix.shape[1]

    with pytest.raises(ValueError):
        transformer.transform(splits.X_train.drop(columns=["tariff_plan"]))


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def test_classification_metrics_and_threshold_selection_are_real_values():
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_prob = np.array([0.05, 0.2, 0.4, 0.35, 0.7, 0.9])

    metrics = binary_classification_metrics(y_true, y_prob, threshold=0.5)
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["precision"] <= 1.0
    assert 0.0 <= metrics["recall"] <= 1.0
    assert 0.0 <= metrics["f1"] <= 1.0
    assert 0.0 <= metrics["roc_auc"] <= 1.0
    assert 0.0 <= metrics["pr_auc"] <= 1.0
    assert metrics["confusion_matrix"] == [[3, 0], [1, 2]]

    threshold, threshold_metrics = select_threshold(y_true, y_prob)
    assert 0.05 <= threshold <= 0.95
    assert threshold_metrics["f1"] >= metrics["f1"]

    calibration = calibration_report(y_true, y_prob)
    assert 0.0 <= calibration["brier_score"] <= 1.0
    assert calibration["observed_churn_rate"] == pytest.approx(0.5)
    assert len(calibration["bins"]) == 10


# ---------------------------------------------------------------------------
# Training, registry, and model selection
# ---------------------------------------------------------------------------


def test_training_compares_all_algorithms_and_selects_validation_champion(trained_registry):
    result = trained_registry
    comparison = result["comparison"]
    comparison_by_id = {entry["model_id"]: entry for entry in comparison}
    algorithms = {entry["algorithm_key"] for entry in comparison}

    assert algorithms == set(training.ALGORITHM_KEYS)
    assert len(comparison) == 5

    champion = comparison_by_id[result["champion_model_id"]]
    best_validation = max(entry["validation_metrics"]["pr_auc"] for entry in comparison)
    assert champion["validation_metrics"]["pr_auc"] == pytest.approx(best_validation)
    assert champion["model_id"] == result["champion_model_id"]
    assert champion["selected_as_champion"] is True
    assert champion["test_metrics"], "The champion must have untouched test metrics."
    assert champion["validation_metrics"]["support"]["total"] > 0
    assert champion["test_metrics"]["support"]["total"] > 0

    for entry in comparison:
        if entry["model_id"] != result["champion_model_id"]:
            assert entry["test_metrics"] == {}


def test_registry_persists_metadata_artifacts_and_comparison(trained_registry):
    result = trained_registry
    champion_id = result["champion_model_id"]
    metadata = model_registry.get_model_metadata(champion_id)
    public = model_registry.public_model_metadata(metadata)

    assert metadata["dataset_name"] == "Iranian Churn"
    assert metadata["dataset_checksum_sha256"] == ml_dataset.DATASET_EXPECTED_SHA256
    assert metadata["feature_schema"]
    assert metadata["artifact_file"]
    assert metadata["artifact_sha256"]
    assert "artifact_file" not in public
    assert "artifact_sha256" not in public
    assert model_registry.get_active_model_id() == champion_id

    artifact = model_registry.ARTIFACTS_DIR / metadata["artifact_file"]
    assert artifact.is_file()

    comparison = model_registry.get_comparison()
    assert comparison["champion_model_id"] == champion_id
    assert len(comparison["models"]) == 5
    assert comparison["selection_metric"] == "validation_pr_auc"


def test_artifact_loading_verifies_checksum_and_model_identity(trained_registry, monkeypatch):
    champion_id = trained_registry["champion_model_id"]
    model_registry.clear_artifact_cache()
    pipeline = model_registry.load_pipeline(champion_id)
    assert hasattr(pipeline, "predict_proba")

    monkeypatch.setattr(model_registry, "_sha256_file", lambda _path: "not-the-registered-checksum")
    model_registry.clear_artifact_cache()
    with pytest.raises(model_registry.ModelArtifactError):
        model_registry.load_pipeline(champion_id)


def test_training_lock_rejects_concurrent_runs(trained_registry):
    with model_registry.training_lock(timeout=0.0):
        with pytest.raises(model_registry.TrainingInProgressError):
            training.train_models(
                training.TrainingConfig(quick=True, max_rows=150, cv_folds=2, tune=False)
            )


# ---------------------------------------------------------------------------
# Inference and feature-schema validation
# ---------------------------------------------------------------------------


def test_model_specific_feature_validation_rejects_missing_extra_and_non_finite_values(trained_registry):
    schema = inference.get_model_schema(trained_registry["champion_model_id"])["feature_schema"]
    features = _sample_features()
    inference.validate_features(schema, features)

    missing = dict(features)
    missing.pop("status")
    with pytest.raises(inference.FeatureValidationError) as missing_error:
        inference.validate_features(schema, missing)
    assert "status" in missing_error.value.missing_features

    extra = dict(features)
    extra["not_a_real_feature"] = 1
    with pytest.raises(inference.FeatureValidationError) as extra_error:
        inference.validate_features(schema, extra)
    assert "not_a_real_feature" in extra_error.value.extra_features

    non_finite = dict(features)
    non_finite["customer_value"] = float("nan")
    with pytest.raises(inference.FeatureValidationError) as nan_error:
        inference.validate_features(schema, non_finite)
    assert any(item["feature"] == "customer_value" for item in nan_error.value.invalid_features)

    invalid_category = dict(features)
    invalid_category["tariff_plan"] = 99
    with pytest.raises(inference.FeatureValidationError) as category_error:
        inference.validate_features(schema, invalid_category)
    assert any(item["feature"] == "tariff_plan" for item in category_error.value.invalid_features)


def test_prediction_returns_real_probability_and_drift_state(trained_registry):
    model_id = trained_registry["champion_model_id"]
    result = inference.predict_model(model_id, _sample_features())

    assert result["model_id"] == model_id
    assert result["real_data"] is True
    assert 0.0 <= result["churn_probability"] <= 1.0
    assert result["risk_score"] == pytest.approx(result["churn_probability"])
    assert result["risk_label"] in {"high", "low"}
    assert result["threshold"] == pytest.approx(trained_registry["champion"]["threshold"])
    assert result["drift"]["status"] == "insufficient_samples"
    assert result["drift"]["window_size"] >= 1


def test_drift_windows_are_isolated_between_model_versions(trained_registry):
    model_a = trained_registry["models"][0]["model_id"]
    model_b = trained_registry["models"][1]["model_id"]
    ml_drift.reset_all_drift()
    inference.predict_model(model_a, _sample_features())

    drift_a = ml_drift.get_latest_drift(model_a)
    drift_b = ml_drift.get_latest_drift(model_b)
    assert drift_a["window_size"] == 1
    assert drift_b["window_size"] == 0
    assert drift_a["min_samples"] >= 100
    assert drift_a["status"] == "insufficient_samples"

    ml_drift.reset_model_drift(model_a)
    assert ml_drift.get_latest_drift(model_a)["window_size"] == 0


def test_synthetic_demo_model_remains_available_and_separate(trained_registry):
    available = inference.get_available_models()
    ids = {model["model_id"] for model in available["models"]}
    assert inference.SYNTHETIC_MODEL_ID in ids
    assert trained_registry["champion_model_id"] in ids

    synthetic = inference.predict_model(
        inference.SYNTHETIC_MODEL_ID,
        {
            "tenure_months": 8,
            "monthly_charges": 110.5,
            "total_charges": 884.0,
            "support_calls": 5,
            "payment_delay_days": 14.0,
            "contract_type": 0,
            "usage_growth": -0.12,
            "num_services": 2,
        },
    )
    assert synthetic["model_id"] == inference.SYNTHETIC_MODEL_ID
    assert synthetic["is_demo"] is True
    assert 0.0 <= synthetic["churn_probability"] <= 1.0


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------


def test_model_api_lists_dataset_comparison_metrics_and_predictions(trained_registry, monkeypatch):
    monkeypatch.setattr(settings, "MODEL_ADMIN_TOKEN", TEST_TOKEN)
    client = TestClient(_app())
    champion_id = trained_registry["champion_model_id"]

    available = client.get("/models/available")
    assert available.status_code == 200
    payload = available.json()
    assert payload["selection_metric"] == "validation_pr_auc"
    assert any(model["model_id"] == champion_id for model in payload["models"])
    assert any(model["is_demo"] for model in payload["models"])

    dataset = client.get("/models/dataset")
    assert dataset.status_code == 200
    assert dataset.json()["rows"] == 2850
    assert dataset.json()["checksum_verified"] is True

    comparison = client.get("/models/comparison")
    assert comparison.status_code == 200
    assert comparison.json()["champion_model_id"] == champion_id

    metrics = client.get(f"/models/{champion_id}/metrics")
    assert metrics.status_code == 200
    assert metrics.json()["test_metrics"]["pr_auc"] > 0

    prediction = client.post(
        f"/models/{champion_id}/predict",
        json={"features": _sample_features()},
    )
    assert prediction.status_code == 200
    body = prediction.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["model_id"] == champion_id

    missing = dict(_sample_features())
    missing.pop("status")
    rejected = client.post(f"/models/{champion_id}/predict", json={"features": missing})
    assert rejected.status_code == 422
    assert "status" in rejected.json()["detail"]["missing_features"]


def test_model_api_train_and_activate_are_admin_protected(trained_registry, monkeypatch):
    client = TestClient(_app())
    champion_id = trained_registry["champion_model_id"]

    monkeypatch.setattr(settings, "MODEL_ADMIN_TOKEN", None)
    disabled = client.post("/models/train", json={"quick": True, "max_rows": 100})
    assert disabled.status_code == 403

    monkeypatch.setattr(settings, "MODEL_ADMIN_TOKEN", TEST_TOKEN)
    missing = client.post("/models/train", json={"quick": True, "max_rows": 100})
    assert missing.status_code == 401
    wrong = client.post(
        "/models/train",
        json={"quick": True, "max_rows": 100},
        headers={"Authorization": "Bearer wrong"},
    )
    assert wrong.status_code == 401

    def fake_train(config):
        return {
            "champion_model_id": champion_id,
            "champion": {"model_id": champion_id, "model_name": "Test Champion"},
            "trained_at": "2026-01-01T00:00:00+00:00",
        }

    monkeypatch.setattr(training, "train_models", fake_train)
    accepted = client.post(
        "/models/train",
        json={"quick": True, "max_rows": 100},
        headers={"Authorization": f"Bearer {TEST_TOKEN}"},
    )
    assert accepted.status_code == 200
    assert accepted.json()["champion_model_id"] == champion_id

    def fake_activate(model_id):
        return {"model_id": model_id, "model_name": "Test Champion", "active": True}

    monkeypatch.setattr(inference, "activate_real_model", fake_activate)
    activated = client.post(
        f"/models/{champion_id}/activate",
        headers={"Authorization": f"Bearer {TEST_TOKEN}"},
    )
    assert activated.status_code == 200
    assert activated.json()["active"] is True
