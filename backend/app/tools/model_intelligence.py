"""Agent tools for discovering, comparing, and using registered ML models."""

from __future__ import annotations

import logging
from typing import Any, Dict

from app.ml import inference
from app.ml.inference import FeatureValidationError
from app.tools.registry import register_tool

logger = logging.getLogger(__name__)


def list_ml_models() -> Dict[str, Any]:
    """List the synthetic demo model and all registered real-data models."""
    try:
        return inference.get_available_models()
    except Exception as exc:
        logger.exception("Could not list ML models")
        return {"success": False, "error": f"Could not list models: {exc}"}


def get_ml_model_schema(model_id: str) -> Dict[str, Any]:
    """Return the required feature schema for a model id."""
    try:
        return inference.get_model_schema(model_id)
    except Exception as exc:
        logger.exception("Could not load schema for model %s", model_id)
        return {"success": False, "error": f"Could not load model schema: {exc}"}


def predict_with_ml_model(model_id: str, features: Dict[str, Any]) -> Dict[str, Any]:
    """Run a real prediction after strict model-specific feature validation.

    Missing or invalid features are returned to the agent as structured data so
    it can request them from the user. This tool never fills gaps or fabricates
    probabilities.
    """
    if not isinstance(features, dict):
        return {
            "success": False,
            "error": "features must be an object keyed by the model's feature names",
        }
    try:
        return inference.predict_model(model_id, features)
    except FeatureValidationError as exc:
        payload = exc.as_dict()
        payload["model_id"] = model_id
        return payload
    except Exception as exc:
        logger.exception("Could not predict with model %s", model_id)
        return {"success": False, "model_id": model_id, "error": str(exc)}


def compare_ml_models() -> Dict[str, Any]:
    """Compare real-data model metrics while keeping the demo model separate."""
    try:
        return inference.compare_models()
    except Exception as exc:
        logger.exception("Could not compare ML models")
        return {"success": False, "error": f"Could not compare models: {exc}"}


register_tool(
    name="list_ml_models",
    description=(
        "List the synthetic demo model and all registered real-data models, "
        "including model ids, algorithms, versions, active status, and metrics."
    ),
    allowed_specialists=["data_analysis"],
    func=list_ml_models,
    input_schema={"type": "object", "properties": {}, "additionalProperties": False},
)

register_tool(
    name="get_ml_model_schema",
    description=(
        "Get the exact feature schema, ranges, and categorical values required "
        "by a selected model before predicting."
    ),
    allowed_specialists=["data_analysis"],
    func=get_ml_model_schema,
    input_schema={
        "type": "object",
        "properties": {
            "model_id": {
                "type": "string",
                "description": "Model id from list_ml_models.",
            }
        },
        "required": ["model_id"],
        "additionalProperties": False,
    },
)

register_tool(
    name="predict_with_ml_model",
    description=(
        "Predict churn with a specific model. The features object must contain "
        "every field from get_ml_model_schema. Missing or invalid fields are "
        "returned for follow-up; values are never invented."
    ),
    allowed_specialists=["data_analysis"],
    func=predict_with_ml_model,
    input_schema={
        "type": "object",
        "properties": {
            "model_id": {"type": "string"},
            "features": {
                "type": "object",
                "description": "Exact model feature names and numeric values.",
                "additionalProperties": True,
            },
        },
        "required": ["model_id", "features"],
        "additionalProperties": False,
    },
)

register_tool(
    name="compare_ml_models",
    description=(
        "Compare validation and test metrics for real-data models. Synthetic "
        "demo metrics are returned separately and are not directly comparable."
    ),
    allowed_specialists=["data_analysis"],
    func=compare_ml_models,
    input_schema={"type": "object", "properties": {}, "additionalProperties": False},
)
