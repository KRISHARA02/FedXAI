"""Model status Pydantic schemas."""

from typing import List, Optional
from pydantic import BaseModel


class ModelDetail(BaseModel):
    """Schema for individual model status details."""

    id: str
    name: str
    type: str  # 'mri', 'clinical', 'multimodal', 'federated'
    status: str  # 'ready', 'not_implemented', 'training'
    architecture: str
    feature_dim: int
    description: str


class ModelStatusResponse(BaseModel):
    """Schema for GET /api/models endpoint response."""

    models: List[ModelDetail]
