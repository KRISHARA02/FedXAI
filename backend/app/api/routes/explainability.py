from typing import List, Dict, Optional
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from backend.app.core.security import Role, require_permission, verify_api_authorization
from backend.app.schemas.explainability import (
    ExplainabilityRequest,
    ExplainabilityResponse,
    PatientDiagnosisRequest,
)
from backend.app.services.explainability_service import ExplainabilityService
from ml.utils.logger import setup_logger

logger = setup_logger("ExplainabilityAPI")
router = APIRouter()


@router.get("/checkpoints", response_model=List[Dict[str, str]])
def list_explainability_checkpoints(
    auth: str = Depends(verify_api_authorization),
    service: ExplainabilityService = Depends(ExplainabilityService),
) -> List[Dict[str, str]]:
    """Return all available global federated and centralized model checkpoints for XAI inference."""
    return service.list_available_checkpoints()


@router.post(
    "/explain",
    response_model=ExplainabilityResponse,
    status_code=status.HTTP_200_OK,
)
def generate_multimodal_explanation(
    request: ExplainabilityRequest,
    auth: str = Depends(require_permission([Role.ADMIN, Role.RESEARCHER])),
    service: ExplainabilityService = Depends(ExplainabilityService),
) -> ExplainabilityResponse:
    """Generate 3D Grad-CAM, tabular feature attributions, and modality contributions for a sample."""
    try:
        return service.explain_sample(request)
    except FileNotFoundError as fnf:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(fnf)
        )
    except ValueError as ve:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(ve)
        )
    except Exception as e:
        logger.error("Internal error in explainability route: %s", str(e), exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An internal error occurred while generating the explanation.",
        )


@router.post(
    "/diagnose",
    response_model=ExplainabilityResponse,
    status_code=status.HTTP_200_OK,
)
def diagnose_patient(
    request: PatientDiagnosisRequest,
    auth: str = Depends(verify_api_authorization),
    service: ExplainabilityService = Depends(ExplainabilityService),
) -> ExplainabilityResponse:
    """Diagnose patient with custom clinical metrics & 3D MRI, returning prediction + Grad-CAM + SHAP."""
    try:
        return service.diagnose_patient(request)
    except FileNotFoundError as fnf:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(fnf))
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(ve))
    except Exception as e:
        logger.error("Internal error in diagnose route: %s", str(e), exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An internal error occurred while performing patient diagnosis.",
        )


@router.post(
    "/diagnose-file",
    response_model=ExplainabilityResponse,
    status_code=status.HTTP_200_OK,
)
async def diagnose_from_file_upload(
    mri_file: Optional[UploadFile] = File(default=None),
    report_file: Optional[UploadFile] = File(default=None),
    checkpoint_path: Optional[str] = Form(default=None),
    age: float = Form(default=72.0),
    gender: str = Form(default="female"),
    mmse: float = Form(default=24.0),
    cdr_sb: float = Form(default=1.5),
    adas_cog13: float = Form(default=18.0),
    faq: float = Form(default=4.0),
    apoe4: int = Form(default=1),
    auth: str = Depends(verify_api_authorization),
    service: ExplainabilityService = Depends(ExplainabilityService),
) -> ExplainabilityResponse:
    """Diagnose patient from uploaded 3D MRI (.nii/.nii.gz/.pt/.npy) and/or Clinical Lab Report (.csv/.json)."""
    try:
        mri_bytes = await mri_file.read() if mri_file else None
        mri_filename = mri_file.filename if mri_file else None

        report_bytes = await report_file.read() if report_file else None
        report_filename = report_file.filename if report_file else None

        return service.diagnose_from_file(
            mri_bytes=mri_bytes,
            mri_filename=mri_filename,
            report_bytes=report_bytes,
            report_filename=report_filename,
            checkpoint_path=checkpoint_path,
            default_age=age,
            default_gender=gender,
            default_mmse=mmse,
            default_cdr_sb=cdr_sb,
            default_adas_cog13=adas_cog13,
            default_faq=faq,
            default_apoe4=apoe4,
        )
    except FileNotFoundError as fnf:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(fnf))
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(ve))
    except Exception as e:
        logger.error("Internal error in diagnose-file route: %s", str(e), exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An internal error occurred while processing uploaded file: {str(e)}",
        )



