"""Model health, prediction, training, and registry API routes."""

import logging
import secrets
from typing import Any, Dict, Literal

from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field

from app.core.config import settings
from app.ml import dataset as ml_dataset
from app.ml import inference as ml_inference
from app.ml import model_registry as ml_registry
from app.ml import training as ml_training
from app.tools.predictive_ml import get_model_health, predict_risk, retrain_model

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/models", tags=["models"])

# A missing token is handled explicitly so retraining is disabled by default.
_bearer_scheme = HTTPBearer(auto_error=False)

DriftStatus = Literal["insufficient_samples", "no_drift_detected", "drift_detected"]
RiskLabel = Literal["high", "low"]


class PredictRequest(BaseModel):
    """Validated customer features accepted by the churn-risk model."""

    model_config = ConfigDict(extra="forbid")

    tenure_months: float = Field(
        ...,
        ge=0,
        allow_inf_nan=False,
        description="Months the customer has been active.",
    )
    monthly_charges: float = Field(
        ...,
        ge=0,
        allow_inf_nan=False,
        description="Current monthly charge in USD.",
    )
    total_charges: float = Field(
        ...,
        ge=0,
        allow_inf_nan=False,
        description="Lifetime charges in USD.",
    )
    support_calls: int = Field(
        ...,
        ge=0,
        le=1_000_000,
        description="Support tickets opened in the last 90 days.",
    )
    payment_delay_days: float = Field(
        ...,
        ge=0,
        allow_inf_nan=False,
        description="Average payment delay in days.",
    )
    contract_type: Literal[0, 1, 2] = Field(
        ...,
        description="0 = month-to-month, 1 = one year, 2 = two year.",
    )
    usage_growth: float = Field(
        ...,
        allow_inf_nan=False,
        description="Recent product usage growth rate (fraction, e.g. 0.05).",
    )
    num_services: int = Field(
        ...,
        ge=0,
        le=1_000_000,
        description="Number of subscribed services.",
    )


class FeatureDriftStat(BaseModel):
    """KS drift result for one model feature."""

    feature: str
    statistic: float = Field(ge=0.0, le=1.0)
    p_value: float = Field(ge=0.0, le=1.0)
    baseline_mean: float
    current_mean: float
    drift_detected: bool


class PredictResponse(BaseModel):
    """A single real prediction plus the drift state it updated."""

    risk_score: float
    churn_probability: float
    risk_label: RiskLabel
    threshold: float
    model_version: int
    drift_score: float
    drift_p_value: float
    feature_drift: Dict[str, FeatureDriftStat]
    drift_status: DriftStatus
    drift_alpha: float
    drift_insufficient_data: bool
    drift_window_size: int


class ModelHealthResponse(BaseModel):
    """Current model metrics, drift state, and retraining availability."""

    model_version: int
    accuracy: float
    f1_score: float
    latest_drift_score: float
    latest_drift_p_value: float
    latest_feature_drift: Dict[str, FeatureDriftStat]
    drift_status: DriftStatus
    drift_alpha: float
    drift_insufficient_data: bool
    latest_drift_computed_at: str | None
    drift_window_size: int
    drift_min_samples: int
    trained_at: str
    training_samples: int
    feature_count: int
    retrain_enabled: bool


class RetrainResponse(ModelHealthResponse):
    """Updated metrics returned after a successful retrain."""

    retrained: bool


class AvailableModelsResponse(BaseModel):
    """Models that can be selected by the dashboard or specialist agents."""

    default_model_id: str
    active_model_id: str | None = None
    selection_metric: str
    models: list[Dict[str, Any]]


class DatasetResponse(BaseModel):
    """Public metadata for the real UCI dataset."""

    dataset_id: str
    dataset_name: str
    source: str
    doi: str
    license: str
    citation: str
    rows: int
    raw_rows: int
    columns: int
    feature_count: int
    target: str
    class_distribution: Dict[str, Any]
    duplicate_rows: int
    duplicates_removed: int
    missing_values: Dict[str, int]
    checksum_sha256: str
    checksum_verified: bool
    feature_schema: list[Dict[str, Any]]
    limitations: list[str]
    leakage_warnings: list[str]


class ComparisonResponse(BaseModel):
    """Real-model validation/test comparison with synthetic metrics separated."""

    generated_at: str | None = None
    selection_metric: str
    champion_model_id: str | None = None
    active_model_id: str | None = None
    models: list[Dict[str, Any]]
    synthetic_demo: Dict[str, Any] | None = None
    note: str | None = None


class ModelMetricsResponse(BaseModel):
    """Full metrics, schema, and provenance for one model."""

    model_id: str
    model_name: str
    real_data: bool
    is_demo: bool
    algorithm: str | None = None
    dataset_name: str | None = None
    dataset_id: str | None = None
    dataset_checksum_sha256: str | None = None
    dataset_split: Dict[str, Any] = {}
    hyperparameters: Dict[str, Any] = {}
    version: int | None = None
    active: bool = False
    threshold: float
    trained_at: str | None = None
    feature_schema: list[Dict[str, Any]]
    validation_metrics: Dict[str, Any]
    test_metrics: Dict[str, Any]
    cv_metrics: Dict[str, Any]
    validation_calibration: Dict[str, Any]
    test_calibration: Dict[str, Any]
    training_duration_seconds: float | None = None
    prediction_latency_ms: float | None = None
    selection_metric: str
    selected_as_champion: bool = False
    known_limitations: list[str] = []


class ModelPredictionRequest(BaseModel):
    """A flat feature payload validated against a selected model's schema."""

    model_config = ConfigDict(extra="forbid")

    features: Dict[str, Any] = Field(
        ...,
        description="Feature names and values required by the selected model.",
    )


class ModelPredictionResponse(BaseModel):
    """A real prediction from a selected synthetic or real-data model."""

    model_id: str
    model_name: str
    model_version: int
    algorithm: str | None = None
    dataset_name: str | None = None
    real_data: bool
    is_demo: bool
    churn_probability: float
    risk_score: float
    risk_label: RiskLabel
    threshold: float
    latency_ms: float | None = None
    drift: Dict[str, Any]


class TrainRealModelsRequest(BaseModel):
    """Admin-controlled real-data training run."""

    model_config = ConfigDict(extra="forbid")

    activate: bool = True
    quick: bool = False
    max_rows: int | None = Field(None, ge=50, le=10_000)
    cv_folds: int = Field(5, ge=2, le=10)
    tune: bool = True


def _retrain_enabled() -> bool:
    return bool((settings.MODEL_ADMIN_TOKEN or "").strip())


def require_model_admin(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
) -> None:
    """Require the configured server-side bearer token for retraining."""
    expected = settings.MODEL_ADMIN_TOKEN or ""

    if not expected.strip():
        raise HTTPException(
            status_code=403,
            detail=(
                "Model retraining is disabled. Set MODEL_ADMIN_TOKEN on the "
                "server to enable it."
            ),
        )

    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=401,
            detail="A bearer admin token is required.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not secrets.compare_digest(credentials.credentials, expected):
        raise HTTPException(
            status_code=401,
            detail="Invalid admin token.",
            headers={"WWW-Authenticate": "Bearer"},
        )


@router.get("/health", response_model=ModelHealthResponse)
def model_health():
    """Return model metrics, drift state, and whether retraining is enabled."""
    try:
        payload = get_model_health()
        payload["retrain_enabled"] = _retrain_enabled()
        return payload
    except Exception as e:
        logger.exception("Error fetching predictive model health")
        raise HTTPException(status_code=500, detail="Model health check failed.") from e


@router.post("/predict", response_model=PredictResponse)
def predict_model_risk(payload: PredictRequest):
    """Predict churn risk from validated customer features."""
    try:
        return predict_risk(features=payload.model_dump())
    except Exception as e:
        logger.exception("Error predicting customer risk")
        raise HTTPException(status_code=500, detail="Model prediction failed.") from e


@router.post(
    "/retrain",
    response_model=RetrainResponse,
    dependencies=[Depends(require_model_admin)],
)
def retrain_model_endpoint():
    """Retrain the risk model, bump its version, and return updated metrics."""
    try:
        result = retrain_model()
        result["retrain_enabled"] = _retrain_enabled()
        return result
    except Exception as e:
        logger.exception("Error retraining predictive model")
        raise HTTPException(status_code=500, detail="Model retrain failed.") from e


def _model_not_found(model_id: str) -> HTTPException:
    return HTTPException(status_code=404, detail=f"Model '{model_id}' was not found.")


def _feature_validation_error(exc: ml_inference.FeatureValidationError) -> HTTPException:
    return HTTPException(status_code=422, detail=exc.as_dict())


@router.get("/available", response_model=AvailableModelsResponse)
def available_models():
    """List the synthetic demo and all registered real-data models."""
    try:
        return ml_inference.get_available_models()
    except Exception as e:
        logger.exception("Error listing available models")
        raise HTTPException(status_code=500, detail="Could not list available models.") from e


@router.get("/comparison", response_model=ComparisonResponse)
def model_comparison():
    """Return validation/test comparison data; synthetic metrics stay separate."""
    try:
        return ml_inference.compare_models()
    except Exception as e:
        logger.exception("Error loading model comparison")
        raise HTTPException(status_code=500, detail="Could not load model comparison.") from e


@router.get("/dataset", response_model=DatasetResponse)
def real_dataset_information():
    """Return public provenance, statistics, and schema for the real dataset."""
    try:
        return ml_inference.dataset_information()
    except ml_dataset.DatasetUnavailableError as e:
        logger.warning("Real dataset unavailable: %s", e)
        raise HTTPException(
            status_code=503,
            detail=(
                "The real UCI churn dataset is unavailable. "
                "Run the dataset download script on the server."
            ),
        ) from e
    except ml_dataset.DatasetError as e:
        logger.exception("Error validating real dataset")
        raise HTTPException(status_code=500, detail="Real dataset validation failed.") from e
    except Exception as e:
        logger.exception("Error loading real dataset information")
        raise HTTPException(status_code=500, detail="Could not load dataset information.") from e


@router.get("/{model_id}/metrics", response_model=ModelMetricsResponse)
def model_metrics(model_id: str):
    """Return model-specific metrics, feature schema, and provenance."""
    try:
        return ml_inference.get_model_metrics(model_id)
    except ml_registry.ModelNotFoundError as e:
        raise _model_not_found(model_id) from e
    except Exception as e:
        logger.exception("Error loading metrics for model %s", model_id)
        raise HTTPException(status_code=500, detail="Could not load model metrics.") from e


@router.post("/{model_id}/predict", response_model=ModelPredictionResponse)
def predict_with_model(model_id: str, payload: ModelPredictionRequest):
    """Predict with a selected model after enforcing its exact feature schema."""
    try:
        return ml_inference.predict_model(model_id, payload.features)
    except ml_registry.ModelNotFoundError as e:
        raise _model_not_found(model_id) from e
    except ml_registry.ModelArtifactError as e:
        logger.error("Model artifact is incompatible for %s: %s", model_id, e)
        raise HTTPException(status_code=503, detail=str(e)) from e
    except ml_inference.FeatureValidationError as e:
        raise _feature_validation_error(e) from e
    except ml_inference.InferenceError as e:
        logger.warning("Inference failed for model %s: %s", model_id, e)
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.exception("Error predicting with model %s", model_id)
        raise HTTPException(status_code=500, detail="Model prediction failed.") from e


@router.post(
    "/train",
    dependencies=[Depends(require_model_admin)],
)
def train_real_data_models(payload: TrainRealModelsRequest | None = None):
    """Train the supported real-data algorithms and register the champion."""
    request = payload or TrainRealModelsRequest()
    config = ml_training.TrainingConfig(
        cv_folds=request.cv_folds,
        tune=request.tune,
        quick=request.quick,
        max_rows=request.max_rows,
        activate=request.activate,
    )
    try:
        result = ml_training.train_models(config)
        # Keep internal filesystem details out of the admin API response.
        dataset_payload = result.get("dataset")
        if isinstance(dataset_payload, dict):
            public_dataset = {
                key: value
                for key, value in dataset_payload.items()
                if key not in {"path_name", "size_bytes", "expected_checksum_sha256", "download_url"}
            }
            result = {**result, "dataset": public_dataset}
        return result
    except ml_dataset.DatasetUnavailableError as e:
        logger.warning("Training requested without a real dataset: %s", e)
        raise HTTPException(
            status_code=503,
            detail=(
                "The real UCI churn dataset is unavailable. "
                "Run the dataset download script on the server."
            ),
        ) from e
    except (ml_registry.TrainingInProgressError, ml_registry.RegistryLockTimeout) as e:
        logger.warning("Concurrent training attempt rejected: %s", e)
        raise HTTPException(
            status_code=409,
            detail="Another model training run is already in progress.",
        ) from e
    except ml_dataset.DatasetError as e:
        logger.exception("Real dataset validation failed during training")
        raise HTTPException(status_code=500, detail="Real dataset validation failed.") from e
    except ml_training.TrainingError as e:
        logger.exception("Real model training failed")
        raise HTTPException(
            status_code=503,
            detail=(
                "Real model training failed. Verify that the dataset is present "
                "and XGBoost/LightGBM dependencies are installed."
            ),
        ) from e
    except Exception as e:
        logger.exception("Unexpected real model training failure")
        raise HTTPException(status_code=500, detail="Real model training failed.") from e


@router.post(
    "/{model_id}/activate",
    dependencies=[Depends(require_model_admin)],
)
def activate_model_endpoint(model_id: str):
    """Activate a supported registered real-data model."""
    try:
        return ml_inference.activate_real_model(model_id)
    except ml_registry.ModelNotFoundError as e:
        raise _model_not_found(model_id) from e
    except ml_inference.InferenceError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.exception("Error activating model %s", model_id)
        raise HTTPException(status_code=500, detail="Model activation failed.") from e
