"""Real-data machine learning pipeline for the Model Intelligence dashboard.

The existing synthetic demo model remains in ``app.tools.predictive_ml`` and is
intentionally not imported here. This package trains, evaluates, registers, and
serves models fitted on the UCI Iranian Churn dataset.
"""

from app.ml.dataset import (
    DATASET_ID,
    DATASET_LICENSE,
    DATASET_NAME,
    DATASET_URL,
    FEATURE_SCHEMA,
    LIMITATIONS,
    TARGET,
    DatasetError,
    DatasetUnavailableError,
    DatasetValidationError,
    dataset_info,
    load_dataset,
)
from app.ml.inference import (
    SYNTHETIC_MODEL_ID,
    FeatureValidationError,
    InferenceError,
    activate_real_model,
    compare_models,
    dataset_information,
    get_available_models,
    get_model_metrics,
    get_model_schema,
    predict_model,
    train_real_models,
)
from app.ml.training import TrainingConfig, TrainingError, train_models

__all__ = [
    "DATASET_ID",
    "DATASET_LICENSE",
    "DATASET_NAME",
    "DATASET_URL",
    "FEATURE_SCHEMA",
    "LIMITATIONS",
    "SYNTHETIC_MODEL_ID",
    "TARGET",
    "DatasetError",
    "DatasetUnavailableError",
    "DatasetValidationError",
    "FeatureValidationError",
    "InferenceError",
    "TrainingConfig",
    "TrainingError",
    "activate_real_model",
    "compare_models",
    "dataset_info",
    "dataset_information",
    "get_available_models",
    "get_model_metrics",
    "get_model_schema",
    "load_dataset",
    "predict_model",
    "train_models",
    "train_real_models",
]
