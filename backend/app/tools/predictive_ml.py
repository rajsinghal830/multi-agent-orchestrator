"""Lightweight customer-churn risk model with feature drift monitoring.

The module trains a small `GradientBoostingClassifier` on a synthetic customer
churn dataset, persists the fitted artifact locally, exposes a `predict_risk`
tool to the Data Analysis specialist, and provides the state used by the
`/models` API routes.

Heavy ML imports are deliberately kept inside the functions that need them so
importing the tool registry does not make the rest of the orchestrator depend on
the optional ML stack at import time.
"""

import logging
import os
import pickle
import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

from app.tools.registry import register_tool

logger = logging.getLogger(__name__)

FEATURE_NAMES: List[str] = [
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "support_calls",
    "payment_delay_days",
    "contract_type",
    "usage_growth",
    "num_services",
]

FEATURE_DESCRIPTIONS: Dict[str, str] = {
    "tenure_months": "Months the customer has been active",
    "monthly_charges": "Current monthly charge in USD",
    "total_charges": "Lifetime charges in USD",
    "support_calls": "Support tickets opened in the last 90 days",
    "payment_delay_days": "Average payment delay in days",
    "contract_type": "0 = month-to-month, 1 = one year, 2 = two year",
    "usage_growth": "Recent product usage growth rate (fraction, e.g. 0.05)",
    "num_services": "Number of subscribed services",
}

_RANDOM_SEED = 42
_DEFAULT_ARTIFACT_PATH = Path(__file__).resolve().parent / "artifacts" / "churn_risk_model.pkl"
MODEL_ARTIFACT_PATH = Path(
    os.getenv("PREDICTIVE_MODEL_PATH", str(_DEFAULT_ARTIFACT_PATH))
)
DRIFT_WINDOW_SIZE = int(os.getenv("PREDICTIVE_DRIFT_WINDOW", "64"))
DRIFT_MIN_SAMPLES = int(os.getenv("PREDICTIVE_DRIFT_MIN_SAMPLES", "5"))
RISK_THRESHOLD = float(os.getenv("PREDICTIVE_RISK_THRESHOLD", "0.5"))
DRIFT_ALPHA = float(os.getenv("PREDICTIVE_DRIFT_ALPHA", "0.05"))

_lock = threading.RLock()
_bundle: Optional[Dict[str, Any]] = None
_drift_window: Deque[Dict[str, float]] = deque(maxlen=DRIFT_WINDOW_SIZE)
_latest_drift: Dict[str, Any] = {
    "score": 0.0,
    "p_value": 1.0,
    "features": {},
    "window_size": 0,
    "computed_at": None,
    "status": "insufficient_samples",
    "insufficient_data": True,
}


def generate_synthetic_churn_data(seed: int = _RANDOM_SEED, n_samples: int = 1500):
    """Create a small, reproducible synthetic customer-churn dataset."""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(seed)

    tenure_months = rng.integers(1, 73, size=n_samples)
    monthly_charges = np.round(rng.uniform(20.0, 130.0, size=n_samples), 2)
    total_charges = np.round(
        tenure_months * monthly_charges * rng.uniform(0.9, 1.1, size=n_samples), 2
    )
    support_calls = rng.poisson(2.2, size=n_samples)
    payment_delay_days = np.round(rng.exponential(6.0, size=n_samples), 1)
    contract_type = rng.choice([0, 1, 2], size=n_samples, p=[0.5, 0.3, 0.2])
    usage_growth = np.round(rng.normal(0.02, 0.15, size=n_samples), 3)
    num_services = rng.integers(1, 7, size=n_samples)

    logit = (
        -1.6
        + 0.018 * monthly_charges
        + 0.28 * support_calls
        + 0.06 * payment_delay_days
        - 0.045 * tenure_months
        + 0.45 * (contract_type == 0)
        - 0.30 * (contract_type == 2)
        - 1.20 * usage_growth
        - 0.08 * num_services
    )
    churn_probability = 1.0 / (1.0 + np.exp(-logit))
    churned = rng.binomial(1, churn_probability)

    return pd.DataFrame(
        {
            "tenure_months": tenure_months,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "support_calls": support_calls,
            "payment_delay_days": payment_delay_days,
            "contract_type": contract_type,
            "usage_growth": usage_growth,
            "num_services": num_services,
            "churned": churned,
        }
    )


def _train_bundle(version: int, seed: int) -> Dict[str, Any]:
    """Fit a new model bundle on synthetic data and return its artifact data."""
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import train_test_split

    dataframe = generate_synthetic_churn_data(seed=seed)
    features = dataframe[FEATURE_NAMES]
    target = dataframe["churned"]

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=seed,
        stratify=target,
    )

    model = GradientBoostingClassifier(
        n_estimators=120,
        learning_rate=0.05,
        max_depth=3,
        random_state=seed,
    )
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    accuracy = float(accuracy_score(y_test, predictions))
    f1 = float(f1_score(y_test, predictions, zero_division=0))

    baseline = {
        feature: [float(value) for value in x_train[feature].tolist()]
        for feature in FEATURE_NAMES
    }
    feature_defaults = {
        feature: float(x_train[feature].median()) for feature in FEATURE_NAMES
    }

    logger.info(
        "Trained customer-risk model v%s (accuracy=%.4f, f1=%.4f, samples=%s)",
        version,
        accuracy,
        f1,
        len(x_train),
    )

    return {
        "version": version,
        "model": model,
        "feature_names": list(FEATURE_NAMES),
        "feature_defaults": feature_defaults,
        "baseline": baseline,
        "accuracy": accuracy,
        "f1_score": f1,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "training_samples": int(len(x_train)),
    }


def _save_bundle(bundle: Dict[str, Any]) -> None:
    """Persist the model bundle atomically so concurrent readers never see a partial file."""
    MODEL_ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = MODEL_ARTIFACT_PATH.with_suffix(".tmp")
    try:
        with temporary_path.open("wb") as artifact_file:
            pickle.dump(bundle, artifact_file, protocol=pickle.HIGHEST_PROTOCOL)
        temporary_path.replace(MODEL_ARTIFACT_PATH)
    finally:
        if temporary_path.exists():
            temporary_path.unlink(missing_ok=True)


def _load_bundle() -> Dict[str, Any]:
    """Load and validate a saved model artifact."""
    with MODEL_ARTIFACT_PATH.open("rb") as artifact_file:
        bundle = pickle.load(artifact_file)

    required_keys = {
        "version",
        "model",
        "feature_names",
        "baseline",
        "accuracy",
        "f1_score",
    }
    if not required_keys.issubset(bundle):
        raise ValueError("Saved model artifact is missing required fields.")

    if list(bundle["feature_names"]) != FEATURE_NAMES:
        raise ValueError("Saved model artifact feature set does not match the current schema.")

    if "feature_defaults" not in bundle:
        bundle["feature_defaults"] = {
            feature: float(sum(bundle["baseline"][feature]) / len(bundle["baseline"][feature]))
            for feature in bundle["feature_names"]
        }

    return bundle


def _reset_drift_state() -> None:
    global _latest_drift
    _drift_window.clear()
    _latest_drift = {
        "score": 0.0,
        "p_value": 1.0,
        "features": {},
        "window_size": 0,
        "computed_at": None,
        "status": "insufficient_samples",
        "insufficient_data": True,
    }


def _ensure_model_locked() -> Dict[str, Any]:
    """Load the saved artifact, or train and persist a new one on first use."""
    global _bundle

    if _bundle is not None:
        return _bundle

    if MODEL_ARTIFACT_PATH.exists():
        try:
            _bundle = _load_bundle()
            logger.info("Loaded customer-risk model v%s from %s", _bundle["version"], MODEL_ARTIFACT_PATH)
            return _bundle
        except Exception as exc:
            logger.warning(
                "Could not load saved customer-risk model (%s); retraining from scratch.",
                exc,
            )

    _bundle = _train_bundle(version=1, seed=_RANDOM_SEED)
    _save_bundle(_bundle)
    _reset_drift_state()
    return _bundle


def _coerce_record_locked(features: Dict[str, Any]) -> Dict[str, float]:
    """Coerce an incoming feature mapping into the model's numeric schema."""
    bundle = _ensure_model_locked()
    defaults = bundle.get("feature_defaults", {})

    record: Dict[str, float] = {}
    for feature in bundle["feature_names"]:
        raw_value = features.get(feature, defaults.get(feature, 0.0))
        try:
            record[feature] = float(raw_value)
        except (TypeError, ValueError):
            record[feature] = float(defaults.get(feature, 0.0))
    return record


def _compute_drift_locked(records: List[Dict[str, float]]) -> Dict[str, Any]:
    """Compare a window of prediction features against the training baseline."""
    from scipy.stats import ks_2samp

    bundle = _ensure_model_locked()

    if len(records) < DRIFT_MIN_SAMPLES:
        return {
            "score": 0.0,
            "p_value": 1.0,
            "features": {},
            "window_size": len(records),
            "computed_at": datetime.now(timezone.utc).isoformat(),
            "status": "insufficient_samples",
            "insufficient_data": True,
        }

    feature_results: Dict[str, Dict[str, float]] = {}
    statistics: List[float] = []
    p_values: List[float] = []

    for feature in bundle["feature_names"]:
        baseline_values = bundle["baseline"].get(feature, [])
        incoming_values = [record[feature] for record in records]
        if not baseline_values or not incoming_values:
            continue

        statistic, p_value = ks_2samp(baseline_values, incoming_values)
        feature_results[feature] = {
            "feature": feature,
            "statistic": float(statistic),
            "p_value": float(p_value),
            "baseline_mean": float(sum(baseline_values) / len(baseline_values)),
            "current_mean": float(sum(incoming_values) / len(incoming_values)),
            "drift_detected": bool(p_value < DRIFT_ALPHA),
        }
        statistics.append(float(statistic))
        p_values.append(float(p_value))

    if not statistics:
        return {
            "score": 0.0,
            "p_value": 1.0,
            "features": {},
            "window_size": len(records),
            "computed_at": datetime.now(timezone.utc).isoformat(),
            "status": "no_drift_detected",
            "insufficient_data": False,
        }

    return {
        # Overall drift is the strongest per-feature KS statistic in the window.
        "score": max(statistics),
        "p_value": min(p_values),
        "features": feature_results,
        "window_size": len(records),
        "computed_at": datetime.now(timezone.utc).isoformat(),
        "status": "drift_detected" if min(p_values) < DRIFT_ALPHA else "no_drift_detected",
        "insufficient_data": False,
    }


def initialize_model() -> Dict[str, Any]:
    """Load or train the model and return the current health snapshot."""
    with _lock:
        return _health_locked()


def _health_locked() -> Dict[str, Any]:
    bundle = _ensure_model_locked()
    return {
        "model_version": int(bundle["version"]),
        "accuracy": float(bundle["accuracy"]),
        "f1_score": float(bundle["f1_score"]),
        "latest_drift_score": float(_latest_drift["score"]),
        "latest_drift_p_value": float(_latest_drift["p_value"]),
        "latest_feature_drift": _latest_drift["features"],
        "drift_status": _latest_drift.get("status", "insufficient_samples"),
        "drift_alpha": DRIFT_ALPHA,
        "drift_insufficient_data": bool(_latest_drift.get("insufficient_data", True)),
        "latest_drift_computed_at": _latest_drift.get("computed_at"),
        "drift_window_size": len(_drift_window),
        "drift_min_samples": DRIFT_MIN_SAMPLES,
        "trained_at": bundle["trained_at"],
        "training_samples": int(bundle.get("training_samples", 0)),
        "feature_count": len(bundle["feature_names"]),
    }


def get_model_health() -> Dict[str, Any]:
    """Return the current model metrics and latest drift score."""
    with _lock:
        return _health_locked()


def retrain_model() -> Dict[str, Any]:
    """Train a fresh model, persist it, increment the version, and reset drift state."""
    global _bundle

    with _lock:
        current_bundle = _ensure_model_locked()
        new_version = int(current_bundle["version"]) + 1
        new_bundle = _train_bundle(
            version=new_version,
            seed=_RANDOM_SEED + (new_version * 17),
        )
        _save_bundle(new_bundle)
        _bundle = new_bundle
        _reset_drift_state()

        logger.info("Retrained customer-risk model to v%s", new_version)
        result = _health_locked()
        result["retrained"] = True
        return result


def predict_risk(
    features: Optional[Dict[str, Any]] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Predict churn risk for a single customer record and update drift monitoring.

    `features` may be supplied as a nested mapping (the documented tool schema)
    or as flat keyword arguments when a provider emits them directly.
    """
    payload: Dict[str, Any] = {}
    if features is not None:
        if not isinstance(features, dict):
            raise ValueError("'features' must be an object mapping feature names to values.")
        payload.update(features)
    payload.update({key: value for key, value in kwargs.items() if key in FEATURE_NAMES})

    with _lock:
        bundle = _ensure_model_locked()
        record = _coerce_record_locked(payload)

        import pandas as pd

        model_input = pd.DataFrame([record], columns=bundle["feature_names"])
        probability = float(bundle["model"].predict_proba(model_input)[0][1])

        _drift_window.append(record)
        global _latest_drift
        _latest_drift = _compute_drift_locked(list(_drift_window))
        drift = _latest_drift

        return {
            "risk_score": probability,
            "churn_probability": probability,
            "risk_label": "high" if probability >= RISK_THRESHOLD else "low",
            "threshold": RISK_THRESHOLD,
            "model_version": int(bundle["version"]),
            "drift_score": float(drift["score"]),
            "drift_p_value": float(drift["p_value"]),
            "feature_drift": drift["features"],
            "drift_status": drift.get("status", "insufficient_samples"),
            "drift_alpha": DRIFT_ALPHA,
            "drift_insufficient_data": bool(drift.get("insufficient_data", True)),
            "drift_window_size": int(drift["window_size"]),
        }


register_tool(
    name="predict_risk",
    description=(
        "Predict customer churn risk from a feature record and update the "
        "KS-based feature drift monitor. Features: " + ", ".join(FEATURE_NAMES)
    ),
    allowed_specialists=["data_analysis"],
    func=predict_risk,
    input_schema={
        "type": "object",
        "properties": {
            "features": {
                "type": "object",
                "description": (
                    "Customer feature record. Missing values are filled with "
                    "training medians."
                ),
                "properties": {
                    feature: {
                        "type": "number",
                        "description": FEATURE_DESCRIPTIONS[feature],
                    }
                    for feature in FEATURE_NAMES
                },
            }
        },
        "required": ["features"],
    },
)
