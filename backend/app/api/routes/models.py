import logging

from fastapi import APIRouter, HTTPException

from app.tools.predictive_ml import get_model_health, retrain_model

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/models", tags=["models"])


@router.get("/health")
def model_health():
    """Return current model version, accuracy, F1 score, and latest drift score."""
    try:
        return get_model_health()
    except Exception as e:
        logger.error(f"Error fetching predictive model health: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Model health check failed: {str(e)}")


@router.post("/retrain")
def retrain_model_endpoint():
    """Retrain the risk model, bump its version, and return updated metrics."""
    try:
        return retrain_model()
    except Exception as e:
        logger.error(f"Error retraining predictive model: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Model retrain failed: {str(e)}")
