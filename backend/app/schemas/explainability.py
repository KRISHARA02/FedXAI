"""Pydantic schemas for Phase 7 Explainable AI API endpoints."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ExplainabilityRequest(BaseModel):
    """Schema for POST /api/explainability/explain request payload."""

    checkpoint_path: Optional[str] = Field(default=None, description="Path to trained checkpoint file (or uses best global FL checkpoint)")
    sample_index: int = Field(default=0, ge=0, description="Test sample index to explain")


class FeatureContribution(BaseModel):
    """Schema for individual clinical feature attribution."""

    feature: str
    value: float
    importance: float
    direction: str  # 'positive' or 'negative'


class ImagingExplanation(BaseModel):
    """Schema for 3D Grad-CAM imaging explanation."""

    method: str
    target_layer: str
    slice_images: Dict[str, str]  # 'axial', 'sagittal', 'coronal' base64 PNGs


class ClinicalExplanation(BaseModel):
    """Schema for clinical tabular explanation."""

    method: str
    features: List[FeatureContribution]


class MultimodalExplanation(BaseModel):
    """Schema for multimodal modality contribution."""

    method: str
    contributions: Dict[str, float]  # 'mri_percentage', 'clinical_percentage'
    explanation_note: str


class PredictionDetail(BaseModel):
    """Schema for prediction details."""

    class_index: int
    class_name: str
    confidence: float
    probabilities: Dict[str, float]


class ModelDetailInfo(BaseModel):
    """Schema for checkpoint model metadata."""

    checkpoint_path: str
    model_type: str
    federated_round: Any
    xai_methods: Dict[str, str]


class ExplainabilityResponse(BaseModel):
    """Schema for POST /api/explainability/explain response payload."""

    prediction: PredictionDetail
    model_info: ModelDetailInfo
    imaging_explanation: ImagingExplanation
    clinical_explanation: ClinicalExplanation
    multimodal_explanation: MultimodalExplanation


class PatientDiagnosisRequest(BaseModel):
    """Schema for POST /api/explainability/diagnose request payload."""

    checkpoint_path: Optional[str] = Field(default=None, description="Path to model checkpoint")
    age: float = Field(default=72.0, ge=40.0, le=110.0, description="Patient age in years")
    gender: str = Field(default="female", description="Gender ('female' or 'male')")
    mmse: float = Field(default=26.0, ge=0.0, le=30.0, description="Mini-Mental State Examination score (0-30)")
    cdr_sb: float = Field(default=1.5, ge=0.0, le=18.0, description="Clinical Dementia Rating Sum of Boxes (0-18)")
    adas_cog13: float = Field(default=18.0, ge=0.0, le=85.0, description="ADAS-Cog-13 score (0-85)")
    faq: float = Field(default=4.0, ge=0.0, le=30.0, description="Functional Activities Questionnaire score (0-30)")
    apoe4: int = Field(default=1, ge=0, le=2, description="Number of APOE-4 risk alleles (0, 1, 2)")
    mri_source: Optional[str] = Field(default="synthetic", description="MRI volume source ('synthetic', 'sample_index', or 'uploaded')")
    sample_index: Optional[int] = Field(default=0, ge=0, description="Sample index if mri_source is 'sample_index'")

