"""Clinician endpoints: patients, visits, assessments, feedback and report export."""

from datetime import date
from typing import Dict, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from backend.app.core.sessions import current_user
from backend.app.services import clinical_service as svc
from ml.data.cohort import FEATURES

router = APIRouter()


class PatientIn(BaseModel):
    patient_code: str = Field(..., pattern=r"^[A-Za-z0-9\-]{3,20}$", description="Hospital's pseudonymous patient code")
    sex: Literal[0, 1]
    birth_year: int = Field(..., ge=1910, le=2000)
    education_years: float = Field(..., ge=0, le=25)
    consent_ai: bool = True
    consent_training: bool = False


class VisitIn(BaseModel):
    visit_date: date
    clinical_stage: Literal["CN", "MCI", "AD"]
    values: Dict[str, Optional[float]] = Field(default_factory=dict)


class VisitUpdate(BaseModel):
    clinical_stage: Literal["CN", "MCI", "AD"]
    values: Dict[str, Optional[float]]


class WhatIf(BaseModel):
    values: Dict[str, Optional[float]]


class FeedbackIn(BaseModel):
    feedback: Literal["agree", "uncertain", "disagree"]
    note: str = Field(default="", max_length=500)


def _handle(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except svc.NotFound as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc))
    except svc.AssessmentUnavailable as exc:
        raise HTTPException(422, str(exc))
    except ValueError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc))


@router.get("/features")
def list_features(user: dict = Depends(current_user)):
    """The structured parameters of PRD section 4.3 with units and accepted ranges."""
    return [
        {"name": f.name, "label": f.label, "unit": f.unit, "group": f.group, "low": f.low, "high": f.high,
         "required": f.required, "per_visit": f.name in svc.VISIT_FIELDS}
        for f in FEATURES
    ]


@router.get("/patients")
def list_patients(search: str = Query(default="", max_length=20), user: dict = Depends(current_user)):
    return svc.list_patients(search)


@router.post("/patients", status_code=status.HTTP_201_CREATED)
def create_patient(body: PatientIn, user: dict = Depends(current_user)):
    return _handle(svc.create_patient, body.model_dump(), user)


@router.get("/patients/{patient_id}")
def get_patient(patient_id: int, user: dict = Depends(current_user)):
    return _handle(svc.get_patient, patient_id, user)


@router.post("/patients/{patient_id}/visits", status_code=status.HTTP_201_CREATED)
def add_visit(patient_id: int, body: VisitIn, user: dict = Depends(current_user)):
    return _handle(svc.add_visit, patient_id, body.visit_date.isoformat(), body.clinical_stage, body.values, user)


@router.put("/visits/{visit_id}")
def update_visit(visit_id: int, body: VisitUpdate, user: dict = Depends(current_user)):
    return _handle(svc.update_visit, visit_id, body.clinical_stage, body.values, user)


@router.post("/visits/{visit_id}/assessments", status_code=status.HTTP_201_CREATED)
def assess_visit(visit_id: int, user: dict = Depends(current_user)):
    return _handle(svc.run_assessment, visit_id, user)


@router.post("/visits/{visit_id}/what-if")
def what_if(visit_id: int, body: WhatIf, user: dict = Depends(current_user)):
    """Re-run the model on edited values without saving anything (FR-22)."""
    return _handle(svc.run_assessment, visit_id, user, override_values=body.values, store=False)


@router.get("/assessments/{assessment_id}")
def get_assessment(assessment_id: int, user: dict = Depends(current_user)):
    return _handle(svc.get_assessment, assessment_id)


@router.post("/assessments/{assessment_id}/feedback")
def feedback(assessment_id: int, body: FeedbackIn, user: dict = Depends(current_user)):
    return _handle(svc.record_feedback, assessment_id, body.feedback, body.note, user)


@router.get("/assessments/{assessment_id}/report", response_class=HTMLResponse)
def export_report(assessment_id: int, user: dict = Depends(current_user)):
    html = _handle(svc.render_report, assessment_id, user)
    return HTMLResponse(html, headers={"Content-Disposition": f'attachment; filename="fedxai-assessment-{assessment_id}.html"'})
