"""Pydantic schemas for Phase 5 Centralized Training Service."""

import math
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, field_validator


class TrainingStartRequest(BaseModel):
    """Schema for POST /api/training/start request body."""

    model: str = Field(default="multimodal", description="Model architecture: 'multimodal', 'mri', or 'clinical'")
    epochs: int = Field(default=5, ge=1, le=100, description="Number of training epochs")
    batch_size: int = Field(default=16, ge=1, le=128, description="Mini-batch size")
    learning_rate: float = Field(default=0.001, gt=0.0, le=1.0, description="Learning rate")
    optimizer: str = Field(default="adamw", description="Optimizer type")
    scheduler: str = Field(default="none", description="Learning rate scheduler type")
    seed: int = Field(default=42, description="Random seed")

    @field_validator("learning_rate")
    @classmethod
    def validate_learning_rate(cls, v: float) -> float:
        if math.isnan(v) or math.isinf(v):
            raise ValueError("Learning rate must be a finite number.")
        return v




class EpochMetrics(BaseModel):
    """Schema for per-epoch metrics."""

    epoch: int
    train_loss: float
    train_acc: float
    val_loss: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float


class TrainingJobStatusResponse(BaseModel):
    """Schema for GET /api/training/{job_id} endpoint response."""

    job_id: str
    status: str  # 'queued', 'running', 'completed', 'failed', 'cancelled'
    created_at: str
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    model: str
    configuration: Dict[str, Any]
    current_epoch: int
    total_epochs: int
    latest_metrics: Optional[EpochMetrics] = None
    best_metrics: Optional[EpochMetrics] = None
    checkpoint_path: Optional[str] = None
    experiment_dir: Optional[str] = None
    error_message: Optional[str] = None


class TrainingStartResponse(BaseModel):
    """Schema for POST /api/training/start response."""

    job_id: str
    status: str
    message: str


class CheckpointMetadata(BaseModel):
    """Schema for GET /api/training/{job_id}/checkpoint response."""

    job_id: str
    model: str
    best_epoch: int
    best_f1: float
    best_roc_auc: float
    checkpoint_path: str
    file_size_bytes: int
