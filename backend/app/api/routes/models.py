"""Models API route."""

from fastapi import APIRouter, Depends
from backend.app.schemas.models import ModelStatusResponse
from backend.app.services.model_service import ModelService

router = APIRouter()


@router.get("/models", response_model=ModelStatusResponse)
def get_models(service: ModelService = Depends(ModelService)) -> ModelStatusResponse:
    """Return status and details for all machine learning models."""
    return service.get_model_statuses()
