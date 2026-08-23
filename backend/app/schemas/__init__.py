"""Backend Pydantic Schemas Package."""

from backend.app.schemas.datasets import DatasetDetail, DatasetStatusResponse
from backend.app.schemas.explainability import (
    ClinicalExplanation,
    ExplainabilityRequest,
    ExplainabilityResponse,
    FeatureContribution,
    ImagingExplanation,
    MultimodalExplanation,
)
from backend.app.schemas.federated import (
    ClientRoundMetrics,
    FederatedJobStatusResponse,
    FederatedRoundMetrics,
    FederatedStartRequest,
    FederatedStartResponse,
)
from backend.app.schemas.health import HealthResponse
from backend.app.schemas.models import ModelDetail, ModelStatusResponse
from backend.app.schemas.status import PhaseStatus, ProjectStatusResponse
from backend.app.schemas.training import (
    CheckpointMetadata,
    EpochMetrics,
    TrainingJobStatusResponse,
    TrainingStartRequest,
    TrainingStartResponse,
)

__all__ = [
    "HealthResponse",
    "ModelDetail",
    "ModelStatusResponse",
    "DatasetDetail",
    "DatasetStatusResponse",
    "PhaseStatus",
    "ProjectStatusResponse",
    "TrainingStartRequest",
    "TrainingStartResponse",
    "TrainingJobStatusResponse",
    "EpochMetrics",
    "CheckpointMetadata",
    "FederatedStartRequest",
    "FederatedStartResponse",
    "FederatedJobStatusResponse",
    "FederatedRoundMetrics",
    "ClientRoundMetrics",
    "ExplainabilityRequest",
    "ExplainabilityResponse",
    "ImagingExplanation",
    "ClinicalExplanation",
    "MultimodalExplanation",
    "FeatureContribution",
]
