"""Dataset status Pydantic schemas."""

from typing import List
from pydantic import BaseModel


class DatasetDetail(BaseModel):
    """Schema for dataset details."""

    id: str
    name: str
    is_mock: bool
    num_subjects: int
    num_samples: int
    visits: List[str]
    mri_shape: List[int]
    clinical_features: List[str]
    num_classes: int
    class_names: List[str]


class DatasetStatusResponse(BaseModel):
    """Schema for GET /api/datasets endpoint response."""

    datasets: List[DatasetDetail]
