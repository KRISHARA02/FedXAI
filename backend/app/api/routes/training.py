"""FastAPI training API routes for FedXAI Phase 10."""

from typing import List
from fastapi import APIRouter, Depends, HTTPException, status

from backend.app.core.security import Role, require_permission, verify_api_authorization
from backend.app.schemas.training import (
    CheckpointMetadata,
    EpochMetrics,
    TrainingJobStatusResponse,
    TrainingStartRequest,
    TrainingStartResponse,
)
from backend.app.services.training_service import TrainingService
from ml.utils.logger import setup_logger

logger = setup_logger("TrainingAPI")
router = APIRouter()


@router.post(
    "/start",
    response_model=TrainingStartResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def start_training_job(
    request: TrainingStartRequest,
    auth: str = Depends(require_permission([Role.ADMIN, Role.RESEARCHER])),
    service: TrainingService = Depends(TrainingService),
) -> TrainingStartResponse:
    """Start a centralized multimodal training job asynchronously in a background thread."""
    try:
        job_id = service.start_training_job(request)
        return TrainingStartResponse(
            job_id=job_id,
            status="queued",
            message=f"Training job {job_id} successfully queued.",
        )
    except ValueError as ve:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(ve)
        )
    except Exception as e:
        logger.error("Internal error starting training job: %s", str(e), exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An internal error occurred while starting the training job.",
        )


@router.get("", response_model=List[TrainingJobStatusResponse])
def list_training_jobs(
    auth: str = Depends(verify_api_authorization),
    service: TrainingService = Depends(TrainingService),
) -> List[TrainingJobStatusResponse]:
    """Return all active and completed training jobs."""
    return service.list_jobs()


@router.get("/{job_id}", response_model=TrainingJobStatusResponse)
def get_training_job_status(
    job_id: str,
    auth: str = Depends(verify_api_authorization),
    service: TrainingService = Depends(TrainingService),
) -> TrainingJobStatusResponse:
    """Return status and latest metrics for a specific training job."""
    job_status = service.get_job_status(job_id)
    if not job_status:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Training job '{job_id}' not found.",
        )
    return job_status


@router.post("/{job_id}/cancel", response_model=dict)
def cancel_training_job(
    job_id: str,
    auth: str = Depends(require_permission([Role.ADMIN, Role.RESEARCHER])),
    service: TrainingService = Depends(TrainingService),
) -> dict:

    """Attempt to cancel a running training job."""
    success = service.cancel_job(job_id)
    if not success:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Training job '{job_id}' not found.",
        )
    return {
        "job_id": job_id,
        "message": f"Cancellation request registered for job '{job_id}'.",
    }


@router.get("/{job_id}/metrics", response_model=List[EpochMetrics])
def get_training_job_metrics(
    job_id: str,
    auth: str = Depends(verify_api_authorization),
    service: TrainingService = Depends(TrainingService),
) -> List[EpochMetrics]:
    """Return epoch-by-epoch metrics history for a specific training job."""
    metrics = service.get_job_metrics(job_id)
    if metrics is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Training job '{job_id}' not found.",
        )
    return metrics


@router.get("/{job_id}/checkpoint", response_model=CheckpointMetadata)
def get_training_job_checkpoint(
    job_id: str,
    auth: str = Depends(verify_api_authorization),
    service: TrainingService = Depends(TrainingService),
) -> CheckpointMetadata:
    """Return best checkpoint metadata for a specific training job."""
    metadata = service.get_job_checkpoint_metadata(job_id)
    if not metadata:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Checkpoint metadata for job '{job_id}' not found or checkpoint file does not exist yet.",
        )
    return metadata

