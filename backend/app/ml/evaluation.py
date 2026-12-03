"""Evaluation metrics, threshold selection, calibration, and latency checks."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def binary_classification_metrics(
    y_true: np.ndarray | List[int],
    probabilities: np.ndarray | List[float],
    *,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Calculate standard binary classification metrics at one threshold."""
    truth = np.asarray(y_true, dtype=int)
    scores = np.asarray(probabilities, dtype=float)
    if truth.shape[0] != scores.shape[0]:
        raise ValueError("y_true and probabilities must have the same length.")
    if truth.size == 0:
        raise ValueError("Cannot evaluate an empty dataset.")

    predictions = (scores >= threshold).astype(int)
    matrix = confusion_matrix(truth, predictions, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())

    roc_auc = 0.0
    pr_auc = 0.0
    if len(np.unique(truth)) > 1:
        roc_auc = float(roc_auc_score(truth, scores))
        pr_auc = float(average_precision_score(truth, scores))

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(truth, predictions)),
        "precision": float(precision_score(truth, predictions, zero_division=0)),
        "recall": float(recall_score(truth, predictions, zero_division=0)),
        "f1": float(f1_score(truth, predictions, zero_division=0)),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "confusion_matrix": matrix.tolist(),
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp,
        "support": {
            "total": int(truth.size),
            "positive": int(truth.sum()),
            "negative": int(truth.size - truth.sum()),
        },
        "predicted_positive_rate": float(predictions.mean()),
    }


def calibration_report(
    y_true: np.ndarray | List[int],
    probabilities: np.ndarray | List[float],
    *,
    n_bins: int = 10,
) -> Dict[str, Any]:
    """Return Brier score and a reliability curve with bin counts."""
    truth = np.asarray(y_true, dtype=int)
    scores = np.asarray(probabilities, dtype=float)
    if truth.size == 0:
        raise ValueError("Cannot calibrate an empty dataset.")

    clipped = np.clip(scores, 1e-6, 1 - 1e-6)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_indices = np.clip(np.digitize(clipped, edges[1:-1]), 0, n_bins - 1)
    curve: List[Dict[str, Any]] = []
    for index in range(n_bins):
        mask = bin_indices == index
        count = int(mask.sum())
        if count:
            curve.append(
                {
                    "bin": index,
                    "lower": float(edges[index]),
                    "upper": float(edges[index + 1]),
                    "count": count,
                    "mean_predicted": float(clipped[mask].mean()),
                    "observed_rate": float(truth[mask].mean()),
                }
            )
        else:
            curve.append(
                {
                    "bin": index,
                    "lower": float(edges[index]),
                    "upper": float(edges[index + 1]),
                    "count": 0,
                    "mean_predicted": None,
                    "observed_rate": None,
                }
            )

    return {
        "brier_score": float(brier_score_loss(truth, clipped)),
        "mean_predicted_probability": float(clipped.mean()),
        "observed_churn_rate": float(truth.mean()),
        "bins": curve,
    }


def select_threshold(
    y_true: np.ndarray | List[int],
    probabilities: np.ndarray | List[float],
    *,
    minimum: float = 0.05,
    maximum: float = 0.95,
    step: float = 0.01,
) -> Tuple[float, Dict[str, Any]]:
    """Choose a threshold on validation data by maximizing F1.

    Ties are broken by accuracy and then by proximity to 0.5. This function
    must only receive validation data, never the test split.
    """
    thresholds = np.arange(minimum, maximum + (step / 2), step)
    best_threshold = 0.5
    best_metrics = binary_classification_metrics(y_true, probabilities, threshold=0.5)
    best_key = (
        best_metrics["f1"],
        best_metrics["accuracy"],
        -abs(best_threshold - 0.5),
    )

    for threshold in thresholds:
        metrics = binary_classification_metrics(
            y_true,
            probabilities,
            threshold=float(threshold),
        )
        key = (
            metrics["f1"],
            metrics["accuracy"],
            -abs(float(threshold) - 0.5),
        )
        if key > best_key:
            best_key = key
            best_threshold = float(threshold)
            best_metrics = metrics

    return best_threshold, best_metrics


def prediction_latency_ms(
    pipeline: Any,
    features: Any,
    *,
    repeats: int = 3,
) -> float:
    """Measure mean prediction latency per row in milliseconds."""
    if repeats < 1:
        raise ValueError("repeats must be at least 1.")
    durations: List[float] = []
    row_count = max(int(len(features)), 1)
    for _ in range(repeats):
        start = time.perf_counter()
        pipeline.predict_proba(features)
        durations.append((time.perf_counter() - start) * 1000.0)
    return float(np.mean(durations) / row_count)
