"""Overall system project status Pydantic schemas."""

from typing import Dict, List
from pydantic import BaseModel


class PhaseStatus(BaseModel):
    """Schema for individual phase implementation status."""

    phase: int
    name: str
    status: str  # 'completed', 'in_progress', 'planned'


class ProjectStatusResponse(BaseModel):
    """Schema for GET /api/status endpoint response."""

    project_name: str
    current_phase: str
    phases: List[PhaseStatus]
    active_components: Dict[str, str]
