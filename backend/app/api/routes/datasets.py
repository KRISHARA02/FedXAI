"""Datasets API route."""

from fastapi import APIRouter, Depends
from backend.app.schemas.datasets import DatasetStatusResponse
from backend.app.services.dataset_service import DatasetService

router = APIRouter()


@router.get("/datasets", response_model=DatasetStatusResponse)
def get_datasets(service: DatasetService = Depends(DatasetService)) -> DatasetStatusResponse:
    """Return status and details for all available datasets."""
    return service.get_dataset_statuses()
