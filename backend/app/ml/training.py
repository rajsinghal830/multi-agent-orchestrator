"""Reproducible real-data training, model comparison, and champion selection."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from app.ml import drift, model_registry
from app.ml.dataset import (
    DATASET_ID,
    DATASET_NAME,
    FEATURE_SCHEMA,
    LIMITATIONS,
    TARGET,
    load_dataset,
)
from app.ml.evaluation import (
    binary_classification_metrics,
    calibration_report,
    prediction_latency_ms,
    select_threshold,
)
from app.ml.preprocessing import build_preprocessor, split_dataset, split_summary

try:
    from lightgbm import LGBMClassifier
except ImportError:  # pragma: no cover - exercised only when the optional dep is absent
    LGBMClassifier = None  # type: ignore[assignment,misc]

try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover - exercised only when the optional dep is absent
    XGBClassifier = None  # type: ignore[assignment,misc]


ALGORITHM_LABELS = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "gradient_boosting": "Gradient Boosting",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
}
ALGORITHM_KEYS = list(ALGORITHM_LABELS)

SCORING = {
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc",
    "f1": "f1",
    "accuracy": "accuracy",
}


class TrainingError(RuntimeError):
    """Raised when a training run cannot produce a valid champion."""


@dataclass
class TrainingConfig:
    """Controls a reproducible training run.

    ``quick`` and ``max_rows`` are intended for tests and smoke checks. A
    production-style run leaves them at their defaults.
    """

    test_fraction: float = 0.15
    validation_fraction: float = 0.15
    random_state: int = 42
    cv_folds: int = 5
    tune: bool = True
    quick: bool = False
    max_rows: Optional[int] = None
    n_jobs: int = -1
    activate: bool = True


def _next_version(algorithm_key: str) -> int:
    versions = [
        int(metadata.get("version", 0))
        for metadata in model_registry.list_models(public=False)
        if metadata.get("algorithm_key") == algorithm_key
    ]
    return max(versions, default=0) + 1


def _model_id(algorithm_key: str, version: int) -> str:
    slug = algorithm_key.replace("_", "-")
    return f"iranian-churn-{slug}-v{version}"


def _estimator(algorithm_key: str, positive_weight: float, config: TrainingConfig):
    seed = config.random_state
    n_jobs = 1
    if algorithm_key == "logistic_regression":
        return LogisticRegression(
            C=1.0,
            max_iter=2_000,
            solver="liblinear",
            class_weight="balanced",
            random_state=seed,
        )
    if algorithm_key == "random_forest":
        return RandomForestClassifier(
            n_estimators=60 if config.quick else 250,
            max_depth=None,
            min_samples_leaf=1,
            class_weight="balanced_subsample",
            n_jobs=n_jobs,
            random_state=seed,
        )
    if algorithm_key == "gradient_boosting":
        return GradientBoostingClassifier(
            n_estimators=50 if config.quick else 180,
            learning_rate=0.05,
            max_depth=3,
            random_state=seed,
        )
    if algorithm_key == "xgboost":
        if XGBClassifier is None:
            raise TrainingError("xgboost is not installed.")
        return XGBClassifier(
            n_estimators=60 if config.quick else 250,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.9,
            colsample_bytree=0.9,
            scale_pos_weight=positive_weight,
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=n_jobs,
            random_state=seed,
        )
    if algorithm_key == "lightgbm":
        if LGBMClassifier is None:
            raise TrainingError("lightgbm is not installed.")
        return LGBMClassifier(
            n_estimators=60 if config.quick else 250,
            learning_rate=0.05,
            num_leaves=31,
            class_weight="balanced",
            n_jobs=n_jobs,
            random_state=seed,
            verbosity=-1,
        )
    raise TrainingError(f"Unsupported algorithm '{algorithm_key}'.")


def _param_grid(algorithm_key: str, config: TrainingConfig) -> Dict[str, List[Any]]:
    if config.quick or not config.tune:
        return {}
    if algorithm_key == "logistic_regression":
        return {"model__C": [0.1, 1.0, 10.0]}
    if algorithm_key == "random_forest":
        return {
            "model__max_depth": [None, 10],
            "model__min_samples_leaf": [1, 3],
        }
    if algorithm_key == "gradient_boosting":
        return {
            "model__learning_rate": [0.05, 0.1],
            "model__max_depth": [2, 3],
        }
    if algorithm_key == "xgboost":
        return {
            "model__max_depth": [3, 5],
            "model__learning_rate": [0.05, 0.1],
        }
    if algorithm_key == "lightgbm":
        return {
            "model__num_leaves": [15, 31],
            "model__learning_rate": [0.05, 0.1],
        }
    return {}


def _pipeline(algorithm_key: str, positive_weight: float, config: TrainingConfig) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", _estimator(algorithm_key, positive_weight, config)),
        ]
    )


def _cv_summary(cv_result: Dict[str, Any], folds: int) -> Dict[str, Any]:
    summary: Dict[str, Any] = {"folds": folds, "scoring": dict(SCORING)}
    for name in SCORING:
        values = np.asarray(cv_result[f"test_{name}"], dtype=float)
        summary[name] = {
            "mean": float(values.mean()),
            "std": float(values.std()),
            "values": [float(value) for value in values],
        }
    return summary


def _json_safe_params(params: Dict[str, Any]) -> Dict[str, Any]:
    safe: Dict[str, Any] = {}
    for key, value in params.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            safe[key] = value
        else:
            safe[key] = str(value)
    return safe


def _candidate_result(
    algorithm_key: str,
    pipeline: Pipeline,
    validation_probabilities: np.ndarray,
    validation_truth: pd.Series,
    cv_metrics: Dict[str, Any],
    training_duration_seconds: float,
    latency_ms: float,
    threshold: float,
    validation_metrics: Dict[str, Any],
    validation_calibration: Dict[str, Any],
    hyperparameters: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "algorithm_key": algorithm_key,
        "algorithm": ALGORITHM_LABELS[algorithm_key],
        "pipeline": pipeline,
        "validation_probabilities": validation_probabilities,
        "validation_truth": validation_truth,
        "cv_metrics": cv_metrics,
        "training_duration_seconds": training_duration_seconds,
        "prediction_latency_ms": latency_ms,
        "threshold": threshold,
        "validation_metrics": validation_metrics,
        "validation_calibration": validation_calibration,
        "hyperparameters": hyperparameters,
    }


def _train_candidate(
    algorithm_key: str,
    splits: Any,
    config: TrainingConfig,
) -> Dict[str, Any]:
    started = time.perf_counter()
    positives = int(splits.y_train.sum())
    negatives = int(len(splits.y_train) - positives)
    positive_weight = (negatives / positives) if positives else 1.0
    pipeline = _pipeline(algorithm_key, positive_weight, config)
    max_splits = min(config.cv_folds, positives, negatives)
    if max_splits < 2:
        raise TrainingError(
            f"Training split has too few rows per class for cross-validation "
            f"({positives} positive, {negatives} negative)."
        )
    cv = StratifiedKFold(
        n_splits=max_splits,
        shuffle=True,
        random_state=config.random_state,
    )
    grid = _param_grid(algorithm_key, config)
    if grid:
        search = GridSearchCV(
            pipeline,
            param_grid=grid,
            scoring=SCORING,
            refit="pr_auc",
            cv=cv,
            n_jobs=config.n_jobs,
            error_score="raise",
        )
        search.fit(splits.X_train, splits.y_train)
        fitted = search.best_estimator_
        best_params = dict(search.best_params_)
    else:
        fitted = pipeline.fit(splits.X_train, splits.y_train)
        best_params = {}

    cv_result = cross_validate(
        fitted,
        splits.X_train,
        splits.y_train,
        scoring=SCORING,
        cv=cv,
        n_jobs=config.n_jobs,
        error_score="raise",
    )
    cv_metrics = _cv_summary(cv_result, cv.get_n_splits())

    validation_probabilities = fitted.predict_proba(splits.X_validation)[:, 1]
    threshold, validation_metrics = select_threshold(
        splits.y_validation,
        validation_probabilities,
    )
    validation_calibration = calibration_report(
        splits.y_validation,
        validation_probabilities,
    )
    latency = prediction_latency_ms(fitted, splits.X_validation)
    duration = time.perf_counter() - started
    hyperparameters = _json_safe_params(fitted.named_steps["model"].get_params())
    hyperparameters.update({f"grid__{key}": value for key, value in best_params.items()})

    return _candidate_result(
        algorithm_key=algorithm_key,
        pipeline=fitted,
        validation_probabilities=validation_probabilities,
        validation_truth=splits.y_validation,
        cv_metrics=cv_metrics,
        training_duration_seconds=duration,
        latency_ms=latency,
        threshold=threshold,
        validation_metrics=validation_metrics,
        validation_calibration=validation_calibration,
        hyperparameters=hyperparameters,
    )


def _select_champion(candidates: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not candidates:
        raise TrainingError("No model candidates were trained.")
    return max(
        candidates,
        key=lambda item: (
            item["validation_metrics"]["pr_auc"],
            item["validation_metrics"]["roc_auc"],
            item["validation_metrics"]["f1"],
        ),
    )


def train_models(config: Optional[TrainingConfig] = None) -> Dict[str, Any]:
    """Train all supported algorithms and register the comparison.

    The test split is untouched until the champion has been selected. Only the
    champion receives test-set metrics. All models are persisted so an operator
    can inspect or activate a supported model later.
    """
    config = config or TrainingConfig()
    if config.quick:
        config.cv_folds = min(config.cv_folds, 2)

    frame, dataset_metadata = load_dataset()
    splits = split_dataset(
        frame,
        test_fraction=config.test_fraction,
        validation_fraction=config.validation_fraction,
        random_state=config.random_state,
        max_rows=config.max_rows,
    )
    if splits.y_train.nunique() < 2:
        raise TrainingError("Training split must contain both churn classes.")

    with model_registry.training_lock(timeout=0.0):
        candidates: List[Dict[str, Any]] = []
        for algorithm_key in ALGORITHM_KEYS:
            if algorithm_key == "xgboost" and XGBClassifier is None:
                raise TrainingError(
                    "xgboost is required for the real-data pipeline. Install backend dependencies."
                )
            if algorithm_key == "lightgbm" and LGBMClassifier is None:
                raise TrainingError(
                    "lightgbm is required for the real-data pipeline. Install backend dependencies."
                )
            candidates.append(_train_candidate(algorithm_key, splits, config))

        champion = _select_champion(candidates)
        champion_pipeline = champion["pipeline"]
        test_probabilities = champion_pipeline.predict_proba(splits.X_test)[:, 1]
        test_metrics = binary_classification_metrics(
            splits.y_test,
            test_probabilities,
            threshold=champion["threshold"],
        )
        test_calibration = calibration_report(splits.y_test, test_probabilities)

        trained_at = datetime.now(timezone.utc).isoformat()
        version_by_algorithm = {
            candidate["algorithm_key"]: _next_version(candidate["algorithm_key"])
            for candidate in candidates
        }
        champion_model_id = _model_id(
            champion["algorithm_key"],
            version_by_algorithm[champion["algorithm_key"]],
        )

        split_record = split_summary(splits)
        saved_models: List[Dict[str, Any]] = []
        comparison: List[Dict[str, Any]] = []

        for candidate in candidates:
            algorithm_key = candidate["algorithm_key"]
            version = version_by_algorithm[algorithm_key]
            model_id = _model_id(algorithm_key, version)
            is_champion = candidate is champion

            metadata = {
                "model_id": model_id,
                "model_name": f"{DATASET_NAME} - {candidate['algorithm']}",
                "version": version,
                "algorithm": candidate["algorithm"],
                "algorithm_key": algorithm_key,
                "dataset_name": DATASET_NAME,
                "dataset_id": DATASET_ID,
                "dataset_checksum_sha256": dataset_metadata["checksum_sha256"],
                "training_timestamp": trained_at,
                "trained_at": trained_at,
                "threshold": candidate["threshold"],
                "feature_schema": FEATURE_SCHEMA,
                "validation_metrics": candidate["validation_metrics"],
                "test_metrics": test_metrics if is_champion else {},
                "cv_metrics": candidate["cv_metrics"],
                "validation_calibration": candidate["validation_calibration"],
                "test_calibration": test_calibration if is_champion else {},
                "training_duration_seconds": candidate["training_duration_seconds"],
                "prediction_latency_ms": candidate["prediction_latency_ms"],
                "dataset_split": split_record,
                "dataset_class_distribution": dataset_metadata["class_distribution"],
                "hyperparameters": candidate["hyperparameters"],
                "random_seed": config.random_state,
                "selection_metric": model_registry.SELECTION_METRIC,
                "selected_as_champion": is_champion,
                "known_limitations": LIMITATIONS,
                "feature_count": len(FEATURE_SCHEMA),
                "real_data": True,
            }
            comparison_entry = {
                "model_id": model_id,
                "model_name": metadata["model_name"],
                "algorithm": candidate["algorithm"],
                "algorithm_key": algorithm_key,
                "version": version,
                "validation_metrics": candidate["validation_metrics"],
                "test_metrics": test_metrics if is_champion else {},
                "cv_metrics": candidate["cv_metrics"],
                "training_duration_seconds": candidate["training_duration_seconds"],
                "prediction_latency_ms": candidate["prediction_latency_ms"],
                "threshold": candidate["threshold"],
                "trained_at": trained_at,
                "feature_count": len(FEATURE_SCHEMA),
                "active": bool(is_champion and config.activate),
                "selected_as_champion": is_champion,
            }
            baseline = drift.build_drift_baseline(
                splits.X_train,
                model_id=model_id,
                model_version=version,
            )
            saved = model_registry.save_model(
                metadata=metadata,
                pipeline=candidate["pipeline"],
                drift_baseline=baseline,
                comparison_entry=comparison_entry,
                activate=bool(is_champion and config.activate),
                champion_model_id=champion_model_id,
            )
            saved_models.append(saved)
            comparison.append(comparison_entry)

        champion_saved = next(
            model for model in saved_models if model["model_id"] == champion_model_id
        )
        return {
            "dataset": dataset_metadata,
            "training_config": {
                "random_state": config.random_state,
                "cv_folds": config.cv_folds,
                "test_fraction": config.test_fraction,
                "validation_fraction": config.validation_fraction,
                "tune": config.tune,
                "quick": config.quick,
                "max_rows": config.max_rows,
            },
            "split": split_record,
            "models": saved_models,
            "comparison": comparison,
            "champion_model_id": champion_model_id,
            "champion": champion_saved,
            "champion_reason": (
                "Selected by the highest validation PR-AUC, with ROC-AUC and F1 "
                "as deterministic tie-breakers. The untouched test split was "
                "evaluated only after selection."
            ),
            "trained_at": trained_at,
        }
