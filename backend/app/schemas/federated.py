import math
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, field_validator


class FederatedStartRequest(BaseModel):
    """Schema for POST /api/federated/start request payload."""

    num_clients: int = Field(default=3, ge=1, le=20, description="Total simulated or gRPC healthcare clients")
    clients_per_round: int = Field(default=3, ge=1, le=20, description="Clients selected per round")
    num_rounds: int = Field(default=5, ge=1, le=100, description="Total federated rounds")
    local_epochs: int = Field(default=2, ge=1, le=20, description="Local SGD epochs per client")
    learning_rate: float = Field(default=0.001, gt=0.0, le=1.0, description="Local learning rate")
    algorithm: str = Field(default="fedavg", description="Aggregation algorithm ('fedavg')")
    partition_strategy: str = Field(default="iid", description="Data partition strategy ('iid' or 'non_iid')")
    model: str = Field(default="multimodal", description="Target model architecture ('multimodal', 'mri', 'clinical')")

    # Phase 8 Privacy Parameters
    dp_enabled: bool = Field(default=False, description="Toggle Differential Privacy protection")
    dp_clip_norm: float = Field(default=1.0, gt=0.0, description="L2 norm clipping threshold C")
    dp_noise_multiplier: float = Field(default=1.1, ge=0.0, description="Gaussian noise multiplier sigma")
    dp_delta: float = Field(default=1e-5, gt=0.0, lt=1.0, description="Privacy delta parameter")

    # Phase 9 Distributed gRPC Parameters
    fl_mode: str = Field(default="simulated", description="Execution mode ('simulated' or 'distributed')")
    grpc_port: int = Field(default=50051, description="gRPC Coordinator Server Port")
    seed: int = Field(default=42, description="Random seed")

    @field_validator("model")
    @classmethod
    def validate_model_type(cls, v: str) -> str:
        allowed = ("multimodal", "mri", "clinical")
        if v.lower() not in allowed:
            raise ValueError(f"Invalid model architecture '{v}'. Must be one of: {allowed}")
        return v.lower()

    @field_validator("learning_rate", "dp_clip_norm", "dp_noise_multiplier", "dp_delta")
    @classmethod
    def validate_finite_floats(cls, v: float) -> float:
        if math.isnan(v) or math.isinf(v):
            raise ValueError("Parameter must be a finite number.")
        return v



class ClientRoundMetrics(BaseModel):
    """Schema for local client update metrics."""

    client_id: str
    client_name: str
    num_samples: int
    status: str
    metrics: Dict[str, float]
    privacy_meta: Optional[Dict[str, Any]] = None


class FederatedRoundMetrics(BaseModel):
    """Schema for single federated round metrics."""

    round: int
    selected_clients: List[str]
    client_updates: List[ClientRoundMetrics]
    global_metrics: Dict[str, float]
    privacy_accounting: Optional[Dict[str, Any]] = None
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
    privacy_accounting: Optional[Dict[str, Any]] = None
    experiment_dir: Optional[str] = None
    error_message: Optional[str] = None


class FederatedStartResponse(BaseModel):
    """Schema for POST /api/federated/start response."""

    job_id: str
    status: str
    message: str
