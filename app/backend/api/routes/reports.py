"""Role-scoped reports: federation-wide (super administrator), one hospital (its administrator),
clinical (clinicians). Each endpoint requires its own permission; there is no way to ask for a
wider scope than the account has."""

from fastapi import APIRouter, Depends

from backend.core.permissions import require
from backend.services import report_service

router = APIRouter()


@router.get("/global")
def global_report(user: dict = Depends(require("report:view_global"))):
    return report_service.global_report(user)


@router.get("/site")
def site_report(user: dict = Depends(require("report:view_self"))):
    return report_service.site_report(user)


@router.get("/clinical")
def clinical_report(user: dict = Depends(require("report:view_clinical"))):
    return report_service.clinical_report(user)
