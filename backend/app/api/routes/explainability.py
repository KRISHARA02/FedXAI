"""FastAPI Explainable AI API routes for FedXAI Phase 7."""

from typing import List, Dict
from fastapi import APIRouter, Depends, HTTPException, status

from backend.app.schemas.explainability import (
    ExplainabilityRequest,
    ExplainabilityResponse,
)
from backend.app.services.explainability_service import ExplainabilityService

router = APIRouter()


@router.get("/checkpoints", response_model=List[Dict[str, str]])
def list_explainability_checkpoints(
    service: ExplainabilityService = Depends(ExplainabilityService),
) -> List[Dict[str, str]]:
    """Return all available global federated and centralized model checkpoints for XAI inference."""
    return service.list_available_checkpoints()


@router.post(
    "/explain",
    response_model=ExplainabilityResponse,
    status_code=status.HTTP_200_OK,
)
def generate_multimodal_explanation(
    request: ExplainabilityRequest,
    service: ExplainabilityService = Depends(ExplainabilityService),
) -> ExplainabilityResponse:
    """Generate 3D Grad-CAM, tabular feature attributions, and modality contributions for a sample."""
    try:
        return service.explain_sample(request)
    except FileNotFoundError as fnf:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(fnf)
        )
    except ValueError as ve:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(ve)
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e)
        )
