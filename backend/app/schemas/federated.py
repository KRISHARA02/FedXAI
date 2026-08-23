"""Pydantic schemas for Phase 6 Federated Learning API endpoints."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class FederatedStartRequest(BaseModel):
    """Schema for POST /api/federated/start request payload."""

    num_clients: int = Field(default=3, ge=1, le=20, description="Total simulated healthcare clients")
    clients_per_round: int = Field(default=3, ge=1, le=20, description="Clients selected per round")
    num_rounds: int = Field(default=5, ge=1, le=100, description="Total federated rounds")
    local_epochs: int = Field(default=2, ge=1, le=20, description="Local SGD epochs per client")
    learning_rate: float = Field(default=0.001, gt=0.0, le=1.0, description="Local learning rate")
    algorithm: str = Field(default="fedavg", description="Aggregation algorithm ('fedavg')")
    partition_strategy: str = Field(default="iid", description="Data partition strategy ('iid' or 'non_iid')")
    model: str = Field(default="multimodal", description="Target model architecture ('multimodal', 'mri', 'clinical')")
    seed: int = Field(default=42, description="Random seed")


class ClientRoundMetrics(BaseModel):
    """Schema for local client update metrics."""

    client_id: str
    client_name: str
    num_samples: int
    status: str
    metrics: Dict[str, float]


class FederatedRoundMetrics(BaseModel):
    """Schema for single federated round metrics."""

    round: int
    selected_clients: List[str]
    client_updates: List[ClientRoundMetrics]
    global_metrics: Dict[str, float]
    checkpoint_path: str


class FederatedJobStatusResponse(BaseModel):
    """Schema for GET /api/federated/{job_id} status response."""

    job_id: str
    status: str  # 'queued', 'running', 'completed', 'failed', 'cancelled'
    created_at: str
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    current_round: int
    total_rounds: int
    configuration: Dict[str, Any]
    latest_round_metrics: Optional[FederatedRoundMetrics] = None
    best_global_f1: float = 0.0
    experiment_dir: Optional[str] = None
    error_message: Optional[str] = None


class FederatedStartResponse(BaseModel):
    """Schema for POST /api/federated/start response."""

    job_id: str
    status: str
    message: str
