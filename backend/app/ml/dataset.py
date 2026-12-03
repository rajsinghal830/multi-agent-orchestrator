"""Reproducible loading and validation for the UCI Iranian Churn dataset.

The real dataset is the only source used by the real-data training pipeline.
Synthetic data is intentionally kept in ``app.tools.predictive_ml`` as a
separate demo model and is never used as a fallback here.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

DATASET_NAME = "Iranian Churn"
DATASET_ID = "uci-563"
DATASET_URL = "https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset"
DATASET_DOWNLOAD_URL = (
    "https://archive.ics.uci.edu/static/public/563/iranian+churn+dataset.zip"
)
DATASET_DOI = "10.24432/C5JW3Z"
DATASET_LICENSE = "CC BY 4.0"
DATASET_CITATION = (
    "Iranian Churn [Dataset]. (2020). UCI Machine Learning Repository. "
    "https://doi.org/10.24432/C5JW3Z."
)
DATASET_EXPECTED_SHA256 = (
    "90d5fb6bd1630cd4de4b4d28fcf8b4cb92a8f6ab7484605b0799d47386f7dbe1"
)
TARGET = "churn"

DEFAULT_DATASET_PATH = Path(__file__).resolve().parents[2] / "data" / "raw" / "iranian_churn.csv"

RAW_COLUMN_MAP = {
    "Call  Failure": "call_failure",
    "Complains": "complains",
    "Subscription  Length": "subscription_length",
    "Charge  Amount": "charge_amount",
    "Seconds of Use": "seconds_of_use",
    "Frequency of use": "frequency_of_use",
    "Frequency of SMS": "frequency_of_sms",
    "Distinct Called Numbers": "distinct_called_numbers",
    "Age Group": "age_group",
    "Tariff Plan": "tariff_plan",
    "Status": "status",
    "Age": "age",
    "Customer Value": "customer_value",
    "Churn": TARGET,
}

RAW_COLUMNS = list(RAW_COLUMN_MAP.keys())
NORMALIZED_COLUMNS = list(RAW_COLUMN_MAP.values())


class DatasetError(RuntimeError):
    """Base error for dataset problems."""


class DatasetUnavailableError(DatasetError):
    """Raised when the real dataset file is missing."""


class DatasetValidationError(DatasetError):
    """Raised when the dataset does not conform to the expected schema."""


@dataclass(frozen=True)
class FeatureSpec:
    """Public and training schema for one model input."""

    name: str
    label: str
    description: str
    dtype: str
    kind: str
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    categories: Optional[List[int]] = None

    def to_public_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "name": self.name,
            "label": self.label,
            "description": self.description,
            "dtype": self.dtype,
            "kind": self.kind,
            "required": True,
        }
        if self.minimum is not None:
            payload["minimum"] = self.minimum
        if self.maximum is not None:
            payload["maximum"] = self.maximum
        if self.categories is not None:
            payload["categories"] = list(self.categories)
        return payload


FEATURE_SPECS: Tuple[FeatureSpec, ...] = (
    FeatureSpec(
        "call_failure",
        "Call Failures",
        "Number of call failures during the first 9 months.",
        "int",
        "numeric",
        0,
        100,
    ),
    FeatureSpec(
        "complains",
        "Complains",
        "Whether the customer complained during the first 9 months (0 = no, 1 = yes).",
        "int",
        "categorical",
        categories=[0, 1],
    ),
    FeatureSpec(
        "subscription_length",
        "Subscription Length",
        "Number of months the customer has been subscribed.",
        "int",
        "numeric",
        0,
        120,
    ),
    FeatureSpec(
        "charge_amount",
        "Charge Amount",
        "Ordinal charge band; 0 is the lowest band and 10 appears in the released data.",
        "int",
        "numeric",
        0,
        10,
    ),
    FeatureSpec(
        "seconds_of_use",
        "Seconds of Use",
        "Total call duration in seconds during the first 9 months.",
        "int",
        "numeric",
        0,
        50_000,
    ),
    FeatureSpec(
        "frequency_of_use",
        "Frequency of Use",
        "Number of calls during the first 9 months.",
        "int",
        "numeric",
        0,
        1_000,
    ),
    FeatureSpec(
        "frequency_of_sms",
        "Frequency of SMS",
        "Number of SMS messages during the first 9 months.",
        "int",
        "numeric",
        0,
        2_000,
    ),
    FeatureSpec(
        "distinct_called_numbers",
        "Distinct Called Numbers",
        "Number of distinct phone numbers called during the first 9 months.",
        "int",
        "numeric",
        0,
        500,
    ),
    FeatureSpec(
        "age_group",
        "Age Group",
        "Ordinal age band (1 = youngest, 5 = oldest).",
        "int",
        "categorical",
        categories=[1, 2, 3, 4, 5],
    ),
    FeatureSpec(
        "tariff_plan",
        "Tariff Plan",
        "1 = pay-as-you-go, 2 = contractual.",
        "int",
        "categorical",
        categories=[1, 2],
    ),
    FeatureSpec(
        "status",
        "Status",
        "1 = active, 2 = non-active. This may reflect end-of-window account state; see leakage warnings.",
        "int",
        "categorical",
        categories=[1, 2],
    ),
    FeatureSpec(
        "age",
        "Age",
        "Customer age in years.",
        "int",
        "numeric",
        0,
        120,
    ),
    FeatureSpec(
        "customer_value",
        "Customer Value",
        "Calculated customer value supplied by the dataset authors.",
        "float",
        "numeric",
        0,
        10_000,
    ),
)

FEATURE_NAMES = [spec.name for spec in FEATURE_SPECS]
NUMERIC_FEATURES = [spec.name for spec in FEATURE_SPECS if spec.kind == "numeric"]
CATEGORICAL_FEATURES = [spec.name for spec in FEATURE_SPECS if spec.kind == "categorical"]
FEATURE_SCHEMA = [spec.to_public_dict() for spec in FEATURE_SPECS]

LIMITATIONS = [
    "Single telecom operator in Iran; results may not transfer to other markets.",
    "Small dataset (3,150 raw rows) with a 12-month observation window.",
    "Class imbalance: approximately 15.7% churn before duplicate removal.",
    "300 exact duplicate rows are removed before training to reduce leakage.",
    "Several variables are ordinal or integer-encoded; the encoding is not interval-scaled.",
    "The 'status' feature may reflect end-of-window account state and has temporal leakage risk.",
    "'customer_value' is a calculated field whose exact production definition should be verified.",
    "No timestamps are available, so temporal validation is not possible.",
    "Not suitable as a production credit, retention, or eligibility decision system.",
]

LEAKAGE_WARNINGS = [
    "Target 'churn' is excluded from all feature matrices.",
    "No customer identifier column is present in the released dataset.",
    "'status' may describe account state near or after the churn window; monitor and ablate it before production use.",
    "'complains' is documented as a first-9-month aggregate but is strongly associated with churn.",
    "'customer_value' is a calculated field; verify that it does not incorporate future information.",
]


def resolve_dataset_path(path: Optional[str | Path] = None) -> Path:
    """Resolve an explicit path, the environment override, or the default."""
    if path is not None:
        return Path(path).expanduser().resolve()
    configured = os.getenv("REAL_DATASET_PATH")
    if configured:
        return Path(configured).expanduser().resolve()
    return DEFAULT_DATASET_PATH


def compute_sha256(path: Path) -> str:
    """Return the SHA-256 checksum of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Rename the UCI headers (including their double spaces) to snake_case."""
    missing = [column for column in RAW_COLUMNS if column not in frame.columns]
    if missing:
        raise DatasetValidationError(
            "Dataset is missing expected columns: " + ", ".join(repr(c) for c in missing)
        )
    renamed = frame.rename(columns=RAW_COLUMN_MAP)
    return renamed[NORMALIZED_COLUMNS].copy()


def _coerce_numeric(series: pd.Series, feature: FeatureSpec) -> pd.Series:
    coerced = pd.to_numeric(series, errors="coerce")
    invalid = series.notna() & coerced.isna()
    if invalid.any():
        examples = series[invalid].head(3).tolist()
        raise DatasetValidationError(
            f"Feature '{feature.name}' contains non-numeric values: {examples}"
        )
    if feature.dtype == "int":
        non_integer = coerced.notna() & (coerced % 1 != 0)
        if non_integer.any():
            examples = coerced[non_integer].head(3).tolist()
            raise DatasetValidationError(
                f"Feature '{feature.name}' must contain integers, found: {examples}"
            )
    finite = coerced.dropna()
    if not np.isfinite(finite.to_numpy(dtype=float)).all():
        raise DatasetValidationError(f"Feature '{feature.name}' contains non-finite values.")
    if feature.minimum is not None and (finite < feature.minimum).any():
        raise DatasetValidationError(
            f"Feature '{feature.name}' has values below the minimum {feature.minimum}."
        )
    if feature.maximum is not None and (finite > feature.maximum).any():
        raise DatasetValidationError(
            f"Feature '{feature.name}' has values above the maximum {feature.maximum}."
        )
    return coerced


def validate_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate and coerce every feature column without imputing values."""
    validated = frame.copy()
    for spec in FEATURE_SPECS:
        series = validated[spec.name]
        if spec.kind == "numeric":
            validated[spec.name] = _coerce_numeric(series, spec)
            continue

        coerced = pd.to_numeric(series, errors="coerce")
        invalid = series.notna() & coerced.isna()
        if invalid.any():
            examples = series[invalid].head(3).tolist()
            raise DatasetValidationError(
                f"Categorical feature '{spec.name}' contains non-numeric values: {examples}"
            )
        non_integer = coerced.notna() & (coerced % 1 != 0)
        if non_integer.any():
            raise DatasetValidationError(
                f"Categorical feature '{spec.name}' must contain integers."
            )
        allowed = set(spec.categories or [])
        observed = set(int(value) for value in coerced.dropna().unique())
        unexpected = sorted(observed - allowed)
        if unexpected:
            raise DatasetValidationError(
                f"Categorical feature '{spec.name}' has unexpected values: {unexpected}"
            )
        validated[spec.name] = coerced.astype("Int64")
    return validated


def validate_target(series: pd.Series) -> pd.Series:
    """Validate the binary target and reject non-binary labels."""
    if series.isna().any():
        raise DatasetValidationError(
            f"Target '{TARGET}' contains {int(series.isna().sum())} missing values."
        )
    coerced = pd.to_numeric(series, errors="coerce")
    if coerced.isna().any():
        raise DatasetValidationError(f"Target '{TARGET}' contains non-numeric values.")
    non_integer = coerced % 1 != 0
    if non_integer.any():
        raise DatasetValidationError(f"Target '{TARGET}' must contain integer labels.")
    unexpected = sorted(set(int(value) for value in coerced.unique()) - {0, 1})
    if unexpected:
        raise DatasetValidationError(
            f"Target '{TARGET}' must be binary 0/1; found: {unexpected}"
        )
    return coerced.astype(int)


def class_distribution(series: pd.Series) -> Dict[str, Any]:
    """Return counts and churn rate for the binary target."""
    counts = series.value_counts().sort_index()
    total = int(counts.sum())
    return {
        "0": int(counts.get(0, 0)),
        "1": int(counts.get(1, 0)),
        "total": total,
        "churn_rate": float(counts.get(1, 0) / total) if total else 0.0,
    }


def load_dataset(
    path: Optional[str | Path] = None,
    *,
    drop_duplicates: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load, normalize, validate, and de-duplicate the real UCI dataset.

    Raises ``DatasetUnavailableError`` if the file is absent. There is no
    synthetic fallback.
    """
    dataset_path = resolve_dataset_path(path)
    if not dataset_path.exists():
        raise DatasetUnavailableError(
            f"Real dataset not found at {dataset_path}. "
            "Run 'python scripts/download_dataset.py' first. "
            "Synthetic data is not used as a fallback."
        )

    raw = pd.read_csv(dataset_path)
    frame = normalize_columns(raw)
    raw_rows = int(len(frame))

    target = validate_target(frame[TARGET])
    features = validate_features(frame.drop(columns=[TARGET]))
    frame = pd.concat([features, target.rename(TARGET)], axis=1)

    missing_values = {
        column: int(count)
        for column, count in frame.isna().sum().items()
        if int(count) > 0
    }
    duplicate_rows = int(frame.duplicated().sum())
    duplicates_removed = duplicate_rows if drop_duplicates else 0
    if drop_duplicates:
        frame = frame.drop_duplicates().reset_index(drop=True)

    if frame.empty:
        raise DatasetValidationError("Dataset is empty after validation and de-duplication.")

    checksum = compute_sha256(dataset_path)
    metadata: Dict[str, Any] = {
        "dataset_id": DATASET_ID,
        "dataset_name": DATASET_NAME,
        "source": DATASET_URL,
        "download_url": DATASET_DOWNLOAD_URL,
        "doi": DATASET_DOI,
        "license": DATASET_LICENSE,
        "citation": DATASET_CITATION,
        "checksum_sha256": checksum,
        "checksum_verified": checksum == DATASET_EXPECTED_SHA256,
        "expected_checksum_sha256": DATASET_EXPECTED_SHA256,
        "path_name": dataset_path.name,
        "size_bytes": int(dataset_path.stat().st_size),
        "raw_rows": raw_rows,
        "rows": int(len(frame)),
        "columns": int(frame.shape[1]),
        "feature_count": len(FEATURE_SPECS),
        "target": TARGET,
        "class_distribution": class_distribution(frame[TARGET]),
        "duplicate_rows": duplicate_rows,
        "duplicates_removed": duplicates_removed,
        "missing_values": missing_values,
        "missing_value_policy": (
            "Numeric features are median-imputed and categorical features are "
            "most-frequent-imputed inside the training-only preprocessing pipeline."
        ),
        "feature_schema": FEATURE_SCHEMA,
        "limitations": LIMITATIONS,
        "leakage_warnings": LEAKAGE_WARNINGS,
    }
    return frame, metadata


def dataset_info(path: Optional[str | Path] = None) -> Dict[str, Any]:
    """Return public dataset metadata without exposing the raw feature matrix."""
    _, metadata = load_dataset(path)
    return metadata


def feature_schema() -> List[Dict[str, Any]]:
    """Return a copy of the public feature schema."""
    return [dict(item) for item in FEATURE_SCHEMA]


def feature_names() -> List[str]:
    """Return feature names in canonical training order."""
    return list(FEATURE_NAMES)


def schema_signature(schema: Iterable[Dict[str, Any]]) -> str:
    """Stable short signature for a feature schema."""
    parts = []
    for item in schema:
        parts.append(
            "|".join(
                [
                    str(item.get("name")),
                    str(item.get("dtype")),
                    str(item.get("kind")),
                    str(item.get("categories", "")),
                ]
            )
        )
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()[:16]


def spec_by_name() -> Dict[str, FeatureSpec]:
    """Return feature specifications keyed by name."""
    return {spec.name: spec for spec in FEATURE_SPECS}


def schema_as_dicts() -> List[Dict[str, Any]]:
    """Serialize feature specifications for artifacts."""
    return [asdict(spec) for spec in FEATURE_SPECS]
