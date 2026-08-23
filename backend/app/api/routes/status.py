"""Project status API route."""

from fastapi import APIRouter
from backend.app.schemas.status import PhaseStatus, ProjectStatusResponse

router = APIRouter()


@router.get("/status", response_model=ProjectStatusResponse)
def get_project_status() -> ProjectStatusResponse:
    """Return overall FedXAI project phase and implementation progress."""
    phases = [
        PhaseStatus(phase=0, name="Project Foundation & Setup", status="completed"),
        PhaseStatus(phase=1, name="Data Pipeline & Mock ADNI Dataset", status="completed"),
        PhaseStatus(phase=2, name="3D MRI Deep Learning Encoder", status="completed"),
        PhaseStatus(phase=3, name="Tabular Clinical/Cognitive Network", status="completed"),
        PhaseStatus(phase=4, name="Multimodal Feature Fusion", status="completed"),
        PhaseStatus(phase=5, name="Centralized Training Orchestrator", status="completed"),
        PhaseStatus(phase=6, name="Federated Learning Simulation (FedAvg)", status="completed"),
        PhaseStatus(phase=7, name="Explainability (Grad-CAM & SHAP)", status="completed"),
    ]

    active_components = {
        "mri_encoder": "Ready",
        "clinical_net": "Ready",
        "multimodal_fusion": "Ready",
        "federated_learning": "Ready",
        "explainability": "Ready",
    }

    return ProjectStatusResponse(
        project_name="FedXAI",
        current_phase="Phase 7 Completed (3D Grad-CAM, SHAP & Multimodal XAI Integrated)",
        phases=phases,
        active_components=active_components,
    )
