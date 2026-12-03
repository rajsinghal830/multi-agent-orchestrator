"""Preprocessing pipelines and stratified dataset splits for real ML models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.ml.dataset import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET,
    DatasetValidationError,
)


@dataclass(frozen=True)
class DatasetSplits:
    """Train/validation/test partitions with the target separated."""

    X_train: pd.DataFrame
    X_validation: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_validation: pd.Series
    y_test: pd.Series
    random_state: int
    validation_fraction: float
    test_fraction: float


def build_preprocessor() -> ColumnTransformer:
    """Build an unfitted preprocessing transformer.

    The transformer must be fitted only on the training partition. It imputes
    missing values and one-hot-encodes categorical fields so the same object
    can be persisted with the model for inference.
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def split_dataset(
    frame: pd.DataFrame,
    *,
    test_fraction: float = 0.15,
    validation_fraction: float = 0.15,
    random_state: int = 42,
    max_rows: int | None = None,
) -> DatasetSplits:
    """Create stratified train/validation/test splits.

    Validation is used for model selection and threshold tuning. The test
    partition is held out until the champion has been selected. ``max_rows``
    is intended for fast unit/integration tests and is applied with a
    stratified sample before splitting.
    """
    if TARGET not in frame.columns:
        raise DatasetValidationError(f"Dataset is missing target column '{TARGET}'.")
    if test_fraction <= 0 or validation_fraction <= 0:
        raise ValueError("test_fraction and validation_fraction must be positive.")
    if test_fraction + validation_fraction >= 1:
        raise ValueError("test_fraction + validation_fraction must be less than 1.")

    working = frame.copy()
    if max_rows is not None and max_rows < len(working):
        working, _ = train_test_split(
            working,
            train_size=int(max_rows),
            random_state=random_state,
            stratify=working[TARGET],
        )
        working = working.reset_index(drop=True)

    X = working.drop(columns=[TARGET])
    y = working[TARGET].astype(int)

    X_train_validation, X_test, y_train_validation, y_test = train_test_split(
        X,
        y,
        test_size=test_fraction,
        random_state=random_state,
        stratify=y,
    )
    relative_validation = validation_fraction / (1.0 - test_fraction)
    X_train, X_validation, y_train, y_validation = train_test_split(
        X_train_validation,
        y_train_validation,
        test_size=relative_validation,
        random_state=random_state,
        stratify=y_train_validation,
    )

    return DatasetSplits(
        X_train=X_train.reset_index(drop=True),
        X_validation=X_validation.reset_index(drop=True),
        X_test=X_test.reset_index(drop=True),
        y_train=y_train.reset_index(drop=True),
        y_validation=y_validation.reset_index(drop=True),
        y_test=y_test.reset_index(drop=True),
        random_state=random_state,
        validation_fraction=validation_fraction,
        test_fraction=test_fraction,
    )


def split_summary(splits: DatasetSplits) -> Dict[str, Any]:
    """Return counts and churn rates for reproducibility records."""
    result: Dict[str, Any] = {}
    for name, y in (
        ("train", splits.y_train),
        ("validation", splits.y_validation),
        ("test", splits.y_test),
    ):
        total = int(len(y))
        positives = int(y.sum())
        result[name] = {
            "rows": total,
            "churn": positives,
            "non_churn": total - positives,
            "churn_rate": float(positives / total) if total else 0.0,
        }
    result["random_state"] = splits.random_state
    result["validation_fraction"] = splits.validation_fraction
    result["test_fraction"] = splits.test_fraction
    return result


def fit_transform_train(
    preprocessor: ColumnTransformer,
    splits: DatasetSplits,
) -> Tuple[ColumnTransformer, Any, Any]:
    """Fit the transformer on training rows only and transform all partitions."""
    train_matrix = preprocessor.fit_transform(splits.X_train)
    validation_matrix = preprocessor.transform(splits.X_validation)
    test_matrix = preprocessor.transform(splits.X_test)
    return preprocessor, train_matrix, (validation_matrix, test_matrix)
