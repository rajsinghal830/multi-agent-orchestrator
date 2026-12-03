"""Per-model drift monitoring for real-data models.

Numeric features use a two-sample Kolmogorov-Smirnov test. Categorical
features use a chi-square goodness-of-fit test against the training baseline.
Benjamini-Hochberg correction controls the false-discovery rate across
features. Small monitoring windows are reported as insufficient rather than
as evidence of no drift.
"""

from __future__ import annotations

import json
import math
import os
import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import chisquare, ks_2samp

from app.ml import model_registry
from app.ml.dataset import CATEGORICAL_FEATURES, FEATURE_SPECS, NUMERIC_FEATURES

MIN_SAMPLES = int(os.getenv("REAL_DRIFT_MIN_SAMPLES", "100"))
WINDOW_SIZE = int(os.getenv("REAL_DRIFT_WINDOW", "256"))
ALPHA = float(os.getenv("REAL_DRIFT_ALPHA", "0.05"))

DRIFT_LIMITATIONS = [
    "Drift tests describe distribution change, not causal degradation or fairness.",
    "KS and chi-square tests have low power in small monitoring windows.",
    "Chi-square p-values are unreliable when expected category counts are below 5.",
    "The monitoring window is process-local and resets when the API restarts.",
    "Baselines are captured from the training split and should be refreshed after material population changes.",
]

_LOCK = threading.RLock()
_WINDOWS: Dict[str, Deque[Dict[str, float]]] = {}
_LATEST: Dict[str, Dict[str, Any]] = {}
_BASELINE_CACHE: Dict[str, tuple[float, Dict[str, Any]]] = {}


class DriftBaselineError(RuntimeError):
    """Raised when a model baseline is missing or malformed."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _baseline_path(model_id: str) -> Path:
    return model_registry.DRIFT_DIR / f"{model_id}.json"


def build_drift_baseline(
    features: pd.DataFrame,
    *,
    model_id: str,
    model_version: int,
    max_values_per_feature: int = 2500,
) -> Dict[str, Any]:
    """Capture training distributions for later per-model drift tests."""
    payload: Dict[str, Any] = {
        "model_id": model_id,
        "model_version": int(model_version),
        "created_at": _utc_now(),
        "min_samples": MIN_SAMPLES,
        "window_size": WINDOW_SIZE,
        "alpha": ALPHA,
        "features": {},
        "limitations": DRIFT_LIMITATIONS,
    }

    for spec in FEATURE_SPECS:
        series = features[spec.name].dropna()
        if spec.kind == "numeric":
            values = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            if len(values) > max_values_per_feature:
                rng = np.random.default_rng(42)
                values = rng.choice(values, size=max_values_per_feature, replace=False)
            payload["features"][spec.name] = {
                "kind": "numeric",
                "values": [float(value) for value in values],
                "mean": float(np.mean(values)) if len(values) else 0.0,
                "std": float(np.std(values)) if len(values) else 0.0,
            }
        else:
            counts = series.astype(int).value_counts().sort_index()
            total = int(counts.sum())
            payload["features"][spec.name] = {
                "kind": "categorical",
                "counts": {str(int(key)): int(value) for key, value in counts.items()},
                "proportions": {
                    str(int(key)): float(value / total) if total else 0.0
                    for key, value in counts.items()
                },
            }
    return payload


def save_drift_baseline(baseline: Dict[str, Any]) -> None:
    model_id = baseline["model_id"]
    path = _baseline_path(model_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(baseline, handle, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def load_drift_baseline(
    model_id: str,
    *,
    model_version: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    path = _baseline_path(model_id)
    if not path.exists():
        return None
    try:
        mtime = path.stat().st_mtime
        cache_key = f"{path.resolve()}::{mtime}"
        cached = _BASELINE_CACHE.get(cache_key)
        if cached and cached[0] == mtime:
            baseline = cached[1]
        else:
            with path.open("r", encoding="utf-8") as handle:
                baseline = json.load(handle)
            if not isinstance(baseline, dict):
                raise DriftBaselineError("Drift baseline must be a JSON object.")
            _BASELINE_CACHE[cache_key] = (mtime, baseline)
    except (OSError, json.JSONDecodeError) as exc:
        raise DriftBaselineError(f"Could not read drift baseline: {exc}") from exc

    if model_version is not None and int(baseline.get("model_version", -1)) != int(model_version):
        return None
    return baseline


def reset_model_drift(model_id: str) -> None:
    """Clear in-memory observations for a model without touching its baseline."""
    with _LOCK:
        _WINDOWS.pop(model_id, None)
        _LATEST.pop(model_id, None)


def reset_all_drift() -> None:
    with _LOCK:
        _WINDOWS.clear()
        _LATEST.clear()
        _BASELINE_CACHE.clear()


def _insufficient_payload(window_size: int, baseline_available: bool) -> Dict[str, Any]:
    return {
        "score": 0.0,
        "p_value": 1.0,
        "p_value_adjusted": 1.0,
        "features": {},
        "window_size": int(window_size),
        "min_samples": MIN_SAMPLES,
        "alpha": ALPHA,
        "status": "insufficient_samples",
        "insufficient_data": True,
        "baseline_available": baseline_available,
        "computed_at": _utc_now(),
        "correction": "benjamini_hochberg",
        "limitations": DRIFT_LIMITATIONS,
    }


def _benjamini_hochberg(
    p_values: Sequence[float],
    alpha: float,
) -> Tuple[List[float], List[bool]]:
    count = len(p_values)
    if count == 0:
        return [], []
    order = sorted(range(count), key=lambda index: p_values[index])
    adjusted = [1.0] * count
    previous = 1.0
    for rank in range(count - 1, -1, -1):
        index = order[rank]
        value = min(previous, p_values[index] * count / (rank + 1))
        adjusted[index] = min(1.0, max(0.0, value))
        previous = adjusted[index]
    rejected = [value < alpha for value in adjusted]
    return adjusted, rejected


def _numeric_result(
    spec_name: str,
    baseline: Dict[str, Any],
    current_values: np.ndarray,
) -> Optional[Dict[str, Any]]:
    baseline_values = np.asarray(baseline.get("values", []), dtype=float)
    baseline_values = baseline_values[np.isfinite(baseline_values)]
    if len(baseline_values) < 2 or len(current_values) < 2:
        return None
    result = ks_2samp(baseline_values, current_values)
    return {
        "feature": spec_name,
        "kind": "numeric",
        "test": "kolmogorov_smirnov",
        "statistic": float(result.statistic),
        "effect_size": float(result.statistic),
        "p_value": float(result.pvalue),
        "baseline_mean": float(np.mean(baseline_values)),
        "current_mean": float(np.mean(current_values)),
        "baseline_count": int(len(baseline_values)),
        "current_count": int(len(current_values)),
        "drift_detected": False,
        "low_expected_counts": False,
    }


def _categorical_result(
    spec_name: str,
    baseline: Dict[str, Any],
    current_series: pd.Series,
) -> Optional[Dict[str, Any]]:
    current_counts = current_series.astype(int).value_counts().sort_index()
    current_total = int(current_counts.sum())
    if current_total == 0:
        return None

    proportions = baseline.get("proportions", {})
    categories = sorted(
        set(str(key) for key in proportions)
        | set(str(key) for key in current_counts.index)
    )
    observed = [int(current_counts.get(int(category), 0)) for category in categories]
    expected = [float(proportions.get(category, 0.0)) * current_total for category in categories]
    if sum(expected) <= 0:
        return None

    filtered = [
        (category, obs, exp)
        for category, obs, exp in zip(categories, observed, expected)
        if exp > 0
    ]
    categories = [item[0] for item in filtered]
    observed = [item[1] for item in filtered]
    expected = [item[2] for item in filtered]
    if len(observed) < 2:
        return None

    low_expected = any(value < 5 for value in expected)
    result = chisquare(f_obs=observed, f_exp=expected)
    degrees = max(len(observed) - 1, 1)
    effect_size = math.sqrt(float(result.statistic) / max(current_total * degrees, 1))
    return {
        "feature": spec_name,
        "kind": "categorical",
        "test": "chi_square_goodness_of_fit",
        "statistic": float(result.statistic),
        "effect_size": float(min(effect_size, 1.0)),
        "p_value": float(result.pvalue),
        "baseline_distribution": {
            category: float(proportions.get(category, 0.0)) for category in categories
        },
        "current_distribution": {
            category: float(observed_value / current_total)
            for category, observed_value in zip(categories, observed)
        },
        "baseline_count": int(sum(baseline.get("counts", {}).values())),
        "current_count": current_total,
        "drift_detected": False,
        "low_expected_counts": low_expected,
    }


def _compute_drift(
    model_id: str,
    baseline: Dict[str, Any],
    records: Sequence[Dict[str, float]],
) -> Dict[str, Any]:
    current = pd.DataFrame(records)
    results: Dict[str, Dict[str, Any]] = {}
    p_values: List[float] = []
    ordered_names: List[str] = []

    for spec in FEATURE_SPECS:
        if spec.name not in current.columns:
            continue
        series = current[spec.name].dropna()
        if series.empty:
            continue
        baseline_feature = baseline.get("features", {}).get(spec.name)
        if not isinstance(baseline_feature, dict):
            continue

        if spec.kind == "numeric":
            values = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            result = _numeric_result(spec.name, baseline_feature, values)
        else:
            result = _categorical_result(spec.name, baseline_feature, series)

        if result is None:
            continue
        results[spec.name] = result
        p_values.append(result["p_value"])
        ordered_names.append(spec.name)

    adjusted, rejected = _benjamini_hochberg(p_values, ALPHA)
    for name, adjusted_value, is_rejected in zip(ordered_names, adjusted, rejected):
        results[name]["p_value_adjusted"] = float(adjusted_value)
        results[name]["drift_detected"] = bool(is_rejected)

    if not results:
        payload = _insufficient_payload(len(records), baseline_available=True)
        payload["status"] = "no_drift_detected"
        payload["insufficient_data"] = False
        return payload

    overall_score = max(result["effect_size"] for result in results.values())
    overall_p = min(adjusted) if adjusted else 1.0
    detected = any(rejected)
    return {
        "score": float(overall_score),
        "p_value": float(min(p_values)),
        "p_value_adjusted": float(overall_p),
        "features": results,
        "window_size": int(len(records)),
        "min_samples": MIN_SAMPLES,
        "alpha": ALPHA,
        "status": "drift_detected" if detected else "no_drift_detected",
        "insufficient_data": False,
        "baseline_available": True,
        "computed_at": _utc_now(),
        "correction": "benjamini_hochberg",
        "limitations": DRIFT_LIMITATIONS,
    }


def record_prediction(
    model_id: str,
    features: Dict[str, float],
    *,
    model_version: Optional[int] = None,
) -> Dict[str, Any]:
    """Append one real prediction to its model-specific drift window."""
    baseline = load_drift_baseline(model_id, model_version=model_version)
    with _LOCK:
        window = _WINDOWS.setdefault(model_id, deque(maxlen=WINDOW_SIZE))
        window.append(dict(features))
        window_size = len(window)
        if baseline is None:
            payload = _insufficient_payload(window_size, baseline_available=False)
            _LATEST[model_id] = payload
            return payload
        if window_size < MIN_SAMPLES:
            payload = _insufficient_payload(window_size, baseline_available=True)
            _LATEST[model_id] = payload
            return payload
        payload = _compute_drift(model_id, baseline, list(window))
        _LATEST[model_id] = payload
        return payload


def get_latest_drift(model_id: str) -> Dict[str, Any]:
    with _LOCK:
        payload = _LATEST.get(model_id)
        if payload is not None:
            return payload
        window_size = len(_WINDOWS.get(model_id, ()))
        baseline = load_drift_baseline(model_id)
        return _insufficient_payload(window_size, baseline_available=baseline is not None)


def drift_summary() -> Dict[str, Any]:
    return {
        "min_samples": MIN_SAMPLES,
        "window_size": WINDOW_SIZE,
        "alpha": ALPHA,
        "limitations": DRIFT_LIMITATIONS,
        "models_monitored": sorted(_WINDOWS),
    }
