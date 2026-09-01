"""FastAPI federated learning API routes for FedXAI Phase 10."""

from typing import List
from fastapi import APIRouter, Depends, HTTPException, status

from backend.app.core.security import Role, require_permission, verify_api_authorization
from backend.app.schemas.federated import (
    FederatedJobStatusResponse,
    FederatedRoundMetrics,
    FederatedStartRequest,
    FederatedStartResponse,
)
from backend.app.services.federated_service import FederatedService
from ml.utils.logger import setup_logger

logger = setup_logger("FederatedAPI")
router = APIRouter()


@router.post(
    "/start",
    response_model=FederatedStartResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def start_federated_simulation(
    request: FederatedStartRequest,
    auth: str = Depends(require_permission([Role.ADMIN, Role.RESEARCHER])),
    service: FederatedService = Depends(FederatedService),
) -> FederatedStartResponse:
    """Start an asynchronous multi-client federated learning simulation using FedAvg aggregation."""
    try:
        job_id = service.start_federated_job(request)
        return FederatedStartResponse(
            job_id=job_id,
            status="started",
            message=f"Federated learning job '{job_id}' successfully queued.",
        )
    except ValueError as ve:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(ve)
        )
    except Exception as e:
        logger.error("Internal error starting federated simulation: %s", str(e), exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An internal error occurred while starting the federated job.",
        )


@router.get("", response_model=List[FederatedJobStatusResponse])
def list_federated_jobs(
    auth: str = Depends(verify_api_authorization),
    service: FederatedService = Depends(FederatedService),
) -> List[FederatedJobStatusResponse]:
    """Return all active and historic federated learning jobs."""
    return service.list_jobs()


@router.get("/{job_id}", response_model=FederatedJobStatusResponse)
def get_federated_job_status(
    job_id: str,
    auth: str = Depends(verify_api_authorization),
    service: FederatedService = Depends(FederatedService),
) -> FederatedJobStatusResponse:
    """Return status and latest round metrics for a specific federated job."""
    job_status = service.get_job_status(job_id)
    if not job_status:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Federated job '{job_id}' not found.",
        )
    return job_status


@router.get("/{job_id}/rounds", response_model=List[FederatedRoundMetrics])
def get_federated_job_rounds(
    job_id: str,
    auth: str = Depends(verify_api_authorization),
    service: FederatedService = Depends(FederatedService),
) -> List[FederatedRoundMetrics]:
    """Return round-by-round client updates and global metric history for a specific federated job."""
    rounds = service.get_job_rounds(job_id)
    if rounds is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Federated job '{job_id}' not found.",
        )
    return rounds


@router.post("/{job_id}/stop", response_model=dict)
def stop_federated_job(
    job_id: str,
    auth: str = Depends(require_permission([Role.ADMIN, Role.RESEARCHER])),
    service: FederatedService = Depends(FederatedService),
) -> dict:

    """Attempt to stop/cancel a running federated job."""
    success = service.stop_job(job_id)
    if not success:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Federated job '{job_id}' not found.",
        )
    return {
        "job_id": job_id,
        "message": f"Stop request registered for federated job '{job_id}'.",
    }

