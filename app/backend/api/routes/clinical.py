"""Clinician endpoints: patients, visits, assessments, feedback and report export.

Patient records belong to this node's hospital: every endpoint is open only to that hospital's clinicians
(backend.core.permissions.require_node_clinician). Administrators and the Site Agent never read them.
"""

from datetime import date
from typing import Dict, Literal, Optional

from fastapi import APIRouter, Depends, File, HTTPException, Path, Query, Response, UploadFile, status
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from backend.core.permissions import require_node_clinician
from backend.services import clinical_service as svc
from backend.services import hospital_service, scan_service
from ml.data.cohort import FEATURES

router = APIRouter()


class PatientIn(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=100, description="Patient's name; stays on this node")
    patient_code: str = Field(..., pattern=r"^[A-Za-z0-9\-]{3,20}$", description="Hospital's pseudonymous patient code")
    sex: Literal[0, 1]
    birth_year: int = Field(..., ge=1910, le=2000)
    education_years: float = Field(..., ge=0, le=25)


class VisitIn(BaseModel):
    visit_date: date
    values: Dict[str, Optional[float]] = Field(default_factory=dict)


class VisitUpdate(BaseModel):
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
    except hospital_service.HospitalError as exc:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(exc))
    except ValueError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc))


class EnrollIn(BaseModel):
    education_years: Optional[float] = Field(default=None, ge=0, le=25)


@router.get("/hospital/patients")
def search_hospital_patients(search: str = Query(..., min_length=2, max_length=100),
                             user: dict = Depends(require_node_clinician)):
    """The hospital's registered patients (name or MRN), marked when already in this node's log."""
    return _handle(hospital_service.search_patients, search, user)


@router.post("/hospital/patients/{fhir_id}/enroll", status_code=status.HTTP_201_CREATED)
def enroll_hospital_patient(body: EnrollIn, fhir_id: str = Path(..., pattern=r"^[A-Za-z0-9\-.]{1,64}$"),
                            user: dict = Depends(require_node_clinician)):
    """Add a hospital patient to this node's log (returns the existing entry if already added)."""
    return _handle(hospital_service.enroll, fhir_id, user, body.education_years)


@router.post("/patients/{patient_id}/hospital-import", status_code=status.HTTP_201_CREATED)
def import_hospital_results(patient_id: int, user: dict = Depends(require_node_clinician)):
    """Create today's visit from the hospital's current vitals, lab results, test scores and MRI measurements."""
    return _handle(hospital_service.import_latest, patient_id, user)


@router.get("/features")
def list_features(user: dict = Depends(require_node_clinician)):
    """The structured parameters of PRD section 4.3 with units and accepted ranges."""
    return [
        {"name": f.name, "label": f.label, "unit": f.unit, "group": f.group, "low": f.low, "high": f.high,
         "required": f.required, "per_visit": f.name in svc.VISIT_FIELDS}
        for f in FEATURES
    ]


@router.get("/patients")
def list_patients(search: str = Query(default="", max_length=100), user: dict = Depends(require_node_clinician)):
    return svc.list_patients(search)


@router.post("/patients", status_code=status.HTTP_201_CREATED)
def create_patient(body: PatientIn, user: dict = Depends(require_node_clinician)):
    return _handle(svc.create_patient, body.model_dump(), user)


@router.post("/patients/details-from-scan")
def patient_details_from_scan(file: UploadFile = File(..., description="Zip of DICOM files"), user: dict = Depends(require_node_clinician)):
    """Pre-fill registration from a scan's DICOM header. Nothing is saved."""
    return _handle(scan_service.patient_details_from_scan, file.file, user)


@router.get("/patients/{patient_id}")
def get_patient(patient_id: int, user: dict = Depends(require_node_clinician)):
    return _handle(svc.get_patient, patient_id, user)


@router.post("/patients/{patient_id}/visits", status_code=status.HTTP_201_CREATED)
def add_visit(patient_id: int, body: VisitIn, user: dict = Depends(require_node_clinician)):
    return _handle(svc.add_visit, patient_id, body.visit_date.isoformat(), body.values, user)


@router.put("/visits/{visit_id}")
def update_visit(visit_id: int, body: VisitUpdate, user: dict = Depends(require_node_clinician)):
    return _handle(svc.update_visit, visit_id, body.values, user)


@router.get("/visits/{visit_id}/scans")
def get_scans(visit_id: int, user: dict = Depends(require_node_clinician)):
    return _handle(scan_service.get_scans, visit_id)


@router.post("/visits/{visit_id}/scans", status_code=status.HTTP_201_CREATED)
def upload_scans(visit_id: int, file: UploadFile = File(..., description="Zip of the visit's DICOM files"),
                 user: dict = Depends(require_node_clinician)):
    return _handle(scan_service.upload_scans, visit_id, file.file, user)


@router.post("/visits/{visit_id}/scans/measure", status_code=status.HTTP_202_ACCEPTED)
def measure_scans(visit_id: int, user: dict = Depends(require_node_clinician)):
    """Measure brain volumes from the visit's T1 scan with FastSurfer (takes minutes)."""
    return _handle(scan_service.measure, visit_id, user)


@router.get("/visits/{visit_id}/scans/{scan_file}/slice", response_class=Response)
def scan_slice(visit_id: int, scan_file: str = Path(..., pattern=r"^[a-z0-9_]+\.nii\.gz$"),
               plane: Literal["axial", "coronal", "sagittal"] = "axial", index: Optional[int] = Query(None, ge=0),
               user: dict = Depends(require_node_clinician)):
    png = _handle(scan_service.scan_slice, visit_id, scan_file, plane, index)
    return Response(png, media_type="image/png", headers={"Cache-Control": "private, max-age=300"})


@router.post("/visits/{visit_id}/assessments", status_code=status.HTTP_201_CREATED)
def assess_visit(visit_id: int, user: dict = Depends(require_node_clinician)):
    return _handle(svc.run_assessment, visit_id, user)


@router.post("/visits/{visit_id}/what-if")
def what_if(visit_id: int, body: WhatIf, user: dict = Depends(require_node_clinician)):
    """Re-run the model on edited values without saving anything (FR-22)."""
    return _handle(svc.run_assessment, visit_id, user, override_values=body.values, store=False)


@router.get("/assessments")
def list_assessments(pending: bool = False, limit: int = Query(default=200, ge=1, le=1000), user: dict = Depends(require_node_clinician)):
    return svc.list_assessments(pending, limit)


@router.get("/assessments/{assessment_id}")
def get_assessment(assessment_id: int, user: dict = Depends(require_node_clinician)):
    return _handle(svc.get_assessment, assessment_id)


@router.post("/assessments/{assessment_id}/feedback")
def feedback(assessment_id: int, body: FeedbackIn, user: dict = Depends(require_node_clinician)):
    return _handle(svc.record_feedback, assessment_id, body.feedback, body.note, user)


@router.get("/assessments/{assessment_id}/report", response_class=HTMLResponse)
def export_report(assessment_id: int, user: dict = Depends(require_node_clinician)):
    html = _handle(svc.render_report, assessment_id, user)
    return HTMLResponse(html, headers={"Content-Disposition": f'attachment; filename="fedxai-assessment-{assessment_id}.html"'})
