"""Model-specific inference with strict feature validation and no fabrication."""

from __future__ import annotations

import math
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd

from app.ml import dataset, drift, model_registry, training
from app.ml.dataset import FEATURE_SCHEMA
from app.tools import predictive_ml

SYNTHETIC_MODEL_ID = "synthetic-demo"
SYNTHETIC_MODEL_NAME = "Synthetic Churn Demo"

SYNTHETIC_FEATURE_SCHEMA: List[Dict[str, Any]] = [
    {
        "name": "tenure_months",
        "label": "Tenure (months)",
        "description": "Months the customer has been active.",
        "dtype": "float",
        "kind": "numeric",
        "required": True,
        "minimum": 0.0,
        "maximum": 1200.0,
    },
    {
        "name": "monthly_charges",
        "label": "Monthly Charges",
        "description": "Current monthly charge.",
        "dtype": "float",
        "kind": "numeric",
        "required": True,
        "minimum": 0.0,
        "maximum": 100_000.0,
    },
    {
        "name": "total_charges",
        "label": "Total Charges",
        "description": "Lifetime charges.",
        "dtype": "float",
        "kind": "numeric",
        "required": True,
        "minimum": 0.0,
        "maximum": 10_000_000.0,
    },
    {
        "name": "support_calls",
        "label": "Support Calls",
        "description": "Support tickets opened in the last 90 days.",
        "dtype": "int",
        "kind": "numeric",
        "required": True,
        "minimum": 0,
        "maximum": 1_000_000,
    },
    {
        "name": "payment_delay_days",
        "label": "Payment Delay (days)",
        "description": "Average payment delay in days.",
        "dtype": "float",
        "kind": "numeric",
        "required": True,
        "minimum": 0.0,
        "maximum": 3650.0,
    },
    {
        "name": "contract_type",
        "label": "Contract Type",
        "description": "0 = month-to-month, 1 = one year, 2 = two year.",
        "dtype": "int",
        "kind": "categorical",
        "required": True,
        "categories": [0, 1, 2],
    },
    {
        "name": "usage_growth",
        "label": "Usage Growth",
        "description": "Recent product usage growth rate as a fraction.",
        "dtype": "float",
        "kind": "numeric",
        "required": True,
        "minimum": -1000.0,
        "maximum": 1000.0,
    },
    {
        "name": "num_services",
        "label": "Number of Services",
        "description": "Number of subscribed services.",
        "dtype": "int",
        "kind": "numeric",
        "required": True,
        "minimum": 0,
        "maximum": 1_000_000,
    },
]


class InferenceError(RuntimeError):
    """Base error for model inference."""


class FeatureValidationError(InferenceError):
    """Raised when a model-specific feature payload is incomplete or invalid."""

    def __init__(
        self,
        *,
        missing_features: Optional[List[str]] = None,
        invalid_features: Optional[List[Dict[str, str]]] = None,
        extra_features: Optional[List[str]] = None,
        feature_schema: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        self.missing_features = missing_features or []
        self.invalid_features = invalid_features or []
        self.extra_features = extra_features or []
        self.feature_schema = feature_schema or []
        super().__init__(self.message)

    @property
    def message(self) -> str:
        parts: List[str] = []
        if self.missing_features:
            parts.append("Missing required features: " + ", ".join(self.missing_features))
        if self.invalid_features:
            details = ", ".join(
                f"{item['feature']} ({item['reason']})" for item in self.invalid_features
            )
            parts.append("Invalid features: " + details)
        if self.extra_features:
            parts.append("Unexpected features: " + ", ".join(self.extra_features))
        return "; ".join(parts) or "Invalid feature payload."

    def as_dict(self) -> Dict[str, Any]:
        return {
            "success": False,
            "error": self.message,
            "missing_features": self.missing_features,
            "invalid_features": self.invalid_features,
            "extra_features": self.extra_features,
            "feature_schema": self.feature_schema,
        }


def _validate_numeric(name: str, value: Any, item: Dict[str, Any]) -> float | int:
    if isinstance(value, bool):
        raise ValueError("must be a number, not a boolean")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("must be numeric") from exc
    if not math.isfinite(numeric):
        raise ValueError("must be finite")
    if item.get("dtype") == "int":
        if numeric % 1 != 0:
            raise ValueError("must be an integer")
        numeric = int(numeric)
    minimum = item.get("minimum")
    maximum = item.get("maximum")
    if minimum is not None and numeric < float(minimum):
        raise ValueError(f"must be >= {minimum}")
    if maximum is not None and numeric > float(maximum):
        raise ValueError(f"must be <= {maximum}")
    return numeric


def validate_features(
    schema: List[Dict[str, Any]],
    features: Dict[str, Any],
) -> Dict[str, Any]:
    """Validate a flat feature payload against a model-specific schema.

    Missing values are never imputed at the API boundary. Preprocessing
    imputation is only a training/inference safety net for the training pipeline.
    """
    if not isinstance(features, dict):
        raise FeatureValidationError(
            invalid_features=[{"feature": "<payload>", "reason": "must be an object"}],
            feature_schema=schema,
        )

    schema_names = [item["name"] for item in schema]
    missing = [name for name in schema_names if name not in features]
    extra = sorted(set(features) - set(schema_names))
    invalid: List[Dict[str, str]] = []
    validated: Dict[str, Any] = {}

    for item in schema:
        name = item["name"]
        if name not in features:
            continue
        value = features[name]
        if value is None:
            invalid.append({"feature": name, "reason": "must not be null"})
            continue
        try:
            if item.get("kind") == "categorical":
                numeric = _validate_numeric(name, value, {**item, "dtype": "int"})
                allowed = set(item.get("categories") or [])
                if allowed and numeric not in allowed:
                    raise ValueError(f"must be one of {sorted(allowed)}")
                validated[name] = int(numeric)
            else:
                validated[name] = _validate_numeric(name, value, item)
        except ValueError as exc:
            invalid.append({"feature": name, "reason": str(exc)})

    if missing or extra or invalid:
        raise FeatureValidationError(
            missing_features=missing,
            invalid_features=invalid,
            extra_features=extra,
            feature_schema=schema,
        )
    return validated


def _feature_frame(validated: Dict[str, Any], schema: List[Dict[str, Any]]) -> pd.DataFrame:
    columns = [item["name"] for item in schema]
    return pd.DataFrame([{name: validated[name] for name in columns}], columns=columns)


def _drift_fallback(reason: str) -> Dict[str, Any]:
    return {
        "score": 0.0,
        "p_value": 1.0,
        "p_value_adjusted": 1.0,
        "features": {},
        "window_size": 0,
        "min_samples": drift.MIN_SAMPLES,
        "alpha": drift.ALPHA,
        "status": "insufficient_samples",
        "insufficient_data": True,
        "baseline_available": False,
        "computed_at": datetime.now(timezone.utc).isoformat(),
        "correction": "benjamini_hochberg",
        "error": reason,
    }


def _public_model(model_id: str) -> Dict[str, Any]:
    if model_id == SYNTHETIC_MODEL_ID:
        health = predictive_ml.get_model_health()
        return {
            "model_id": SYNTHETIC_MODEL_ID,
            "model_name": SYNTHETIC_MODEL_NAME,
            "version": int(health["model_version"]),
            "algorithm": "GradientBoostingClassifier",
            "dataset_name": "Synthetic churn demo",
            "real_data": False,
            "active": False,
            "is_demo": True,
            "threshold": float(predictive_ml.RISK_THRESHOLD),
            "trained_at": health["trained_at"],
            "feature_count": len(SYNTHETIC_FEATURE_SCHEMA),
            "selection_metric": "demo_only",
            "metrics_summary": {
                "accuracy": health["accuracy"],
                "f1": health["f1_score"],
                "precision": None,
                "recall": None,
                "roc_auc": None,
                "pr_auc": None,
            },
            "dataset_split": {},
        }
    cached = model_registry.get_public_model_metadata(model_id)
    cached["is_demo"] = False
    return cached


def get_available_models() -> Dict[str, Any]:
    real_models = model_registry.list_models(public=True)
    for model in real_models:
        model["is_demo"] = False
    models = [_public_model(SYNTHETIC_MODEL_ID)] + real_models
    active_model_id = model_registry.get_active_model_id()
    default_model_id = active_model_id or SYNTHETIC_MODEL_ID
    return {
        "default_model_id": default_model_id,
        "active_model_id": active_model_id,
        "selection_metric": model_registry.SELECTION_METRIC,
        "models": models,
    }


def get_model_schema(model_id: str) -> Dict[str, Any]:
    if model_id == SYNTHETIC_MODEL_ID:
        return {
            "model_id": model_id,
            "model_name": SYNTHETIC_MODEL_NAME,
            "real_data": False,
            "feature_schema": [dict(item) for item in SYNTHETIC_FEATURE_SCHEMA],
        }
    metadata = model_registry.get_model_metadata(model_id)
    return {
        "model_id": model_id,
        "model_name": metadata.get("model_name", model_id),
        "real_data": True,
        "feature_schema": [dict(item) for item in metadata.get("feature_schema", FEATURE_SCHEMA)],
    }


def get_model_metrics(model_id: str) -> Dict[str, Any]:
    if model_id == SYNTHETIC_MODEL_ID:
        health = predictive_ml.get_model_health()
        return {
            "model_id": model_id,
            "model_name": SYNTHETIC_MODEL_NAME,
            "real_data": False,
            "is_demo": True,
            "algorithm": "GradientBoostingClassifier",
            "dataset_name": "Synthetic churn demo",
            "threshold": float(predictive_ml.RISK_THRESHOLD),
            "trained_at": health["trained_at"],
            "feature_schema": [dict(item) for item in SYNTHETIC_FEATURE_SCHEMA],
            "validation_metrics": {
                "accuracy": health["accuracy"],
                "f1": health["f1_score"],
                "precision": None,
                "recall": None,
                "roc_auc": None,
                "pr_auc": None,
                "confusion_matrix": [],
            },
            "test_metrics": {},
            "cv_metrics": {},
            "validation_calibration": {},
            "test_calibration": {},
            "training_duration_seconds": None,
            "prediction_latency_ms": None,
            "selection_metric": "demo_only",
            "selected_as_champion": False,
            "known_limitations": [
                "Synthetic demonstration model; not trained on the UCI Iranian Churn dataset.",
                "Synthetic features do not map to real Iranian Churn features.",
            ],
        }

    metadata = model_registry.get_model_metadata(model_id)
    schema = metadata.get("feature_schema", FEATURE_SCHEMA)
    return {
        "model_id": model_id,
        "model_name": metadata.get("model_name", model_id),
        "real_data": True,
        "is_demo": False,
        "algorithm": metadata.get("algorithm"),
        "algorithm_key": metadata.get("algorithm_key"),
        "dataset_name": metadata.get("dataset_name"),
        "dataset_id": metadata.get("dataset_id"),
        "dataset_checksum_sha256": metadata.get("dataset_checksum_sha256"),
        "version": metadata.get("version"),
        "active": bool(metadata.get("active", False)),
        "threshold": metadata.get("threshold"),
        "trained_at": metadata.get("trained_at"),
        "feature_schema": schema,
        "validation_metrics": metadata.get("validation_metrics", {}),
        "test_metrics": metadata.get("test_metrics", {}),
        "cv_metrics": metadata.get("cv_metrics", {}),
        "validation_calibration": metadata.get("validation_calibration", {}),
        "test_calibration": metadata.get("test_calibration", {}),
        "training_duration_seconds": metadata.get("training_duration_seconds"),
        "prediction_latency_ms": metadata.get("prediction_latency_ms"),
        "dataset_split": metadata.get("dataset_split", {}),
        "hyperparameters": metadata.get("hyperparameters", {}),
        "selection_metric": metadata.get("selection_metric", model_registry.SELECTION_METRIC),
        "selected_as_champion": bool(metadata.get("selected_as_champion", False)),
        "known_limitations": metadata.get("known_limitations", []),
    }


def compare_models() -> Dict[str, Any]:
    comparison = model_registry.get_comparison()
    comparison["synthetic_demo"] = _public_model(SYNTHETIC_MODEL_ID)
    comparison["note"] = (
        "Synthetic demo metrics are shown separately and are not comparable to "
        "real-data validation/test results."
    )
    return comparison


def predict_model(model_id: str, features: Dict[str, Any]) -> Dict[str, Any]:
    if model_id == SYNTHETIC_MODEL_ID:
        validated = validate_features(SYNTHETIC_FEATURE_SCHEMA, features)
        result = predictive_ml.predict_risk(features=validated)
        return {
            "model_id": SYNTHETIC_MODEL_ID,
            "model_name": SYNTHETIC_MODEL_NAME,
            "model_version": result["model_version"],
            "algorithm": "GradientBoostingClassifier",
            "dataset_name": "Synthetic churn demo",
            "real_data": False,
            "is_demo": True,
            "churn_probability": result["churn_probability"],
            "risk_score": result["risk_score"],
            "risk_label": result["risk_label"],
            "threshold": result["threshold"],
            "latency_ms": None,
            "drift": {
                "score": result["drift_score"],
                "p_value": result["drift_p_value"],
                "p_value_adjusted": result["drift_p_value"],
                "features": result["feature_drift"],
                "window_size": result["drift_window_size"],
                "min_samples": predictive_ml.DRIFT_MIN_SAMPLES,
                "alpha": result["drift_alpha"],
                "status": result["drift_status"],
                "insufficient_data": result["drift_insufficient_data"],
                "baseline_available": True,
                "computed_at": datetime.now(timezone.utc).isoformat(),
                "correction": "none",
            },
        }

    metadata = model_registry.get_model_metadata(model_id)
    schema = metadata.get("feature_schema", FEATURE_SCHEMA)
    validated = validate_features(schema, features)
    pipeline = model_registry.load_pipeline(model_id)
    frame = _feature_frame(validated, schema)
    started = time.perf_counter()
    probability = float(pipeline.predict_proba(frame)[0, 1])
    latency_ms = (time.perf_counter() - started) * 1000.0
    threshold = float(metadata.get("threshold", 0.5))
    version = int(metadata.get("version", 1))

    try:
        drift_payload = drift.record_prediction(
            model_id,
            validated,
            model_version=version,
        )
    except Exception as exc:  # prediction should not fail solely because drift state is unavailable
        drift_payload = _drift_fallback(f"Drift tracking unavailable: {exc}")

    return {
        "model_id": model_id,
        "model_name": metadata.get("model_name", model_id),
        "model_version": version,
        "algorithm": metadata.get("algorithm"),
        "algorithm_key": metadata.get("algorithm_key"),
        "dataset_name": metadata.get("dataset_name"),
        "real_data": True,
        "is_demo": False,
        "churn_probability": probability,
        "risk_score": probability,
        "risk_label": "high" if probability >= threshold else "low",
        "threshold": threshold,
        "latency_ms": latency_ms,
        "drift": drift_payload,
    }


def train_real_models(
    *,
    activate: bool = True,
    config: Optional[training.TrainingConfig] = None,
) -> Dict[str, Any]:
    config = config or training.TrainingConfig(activate=activate)
    config.activate = activate
    return training.train_models(config)


def activate_real_model(model_id: str) -> Dict[str, Any]:
    if model_id == SYNTHETIC_MODEL_ID:
        raise InferenceError("The synthetic demo model is always available and is not registered.")
    metadata = model_registry.activate_model(model_id)
    drift.reset_model_drift(model_id)
    metadata["is_demo"] = False
    return metadata


def dataset_information() -> Dict[str, Any]:
    return dataset.dataset_info()
