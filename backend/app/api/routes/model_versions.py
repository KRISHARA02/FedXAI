"""Model registry endpoints (FR-03, FR-25): list versions, activate, roll back."""

from fastapi import APIRouter, Depends, HTTPException, status

from backend.app.core import audit
from backend.app.core.sessions import current_user, require_admin
from backend.app.services import clinical_service
from ml.model_registry import RegistryError

router = APIRouter()


@router.get("")
def list_versions(user: dict = Depends(current_user)):
    return sorted(clinical_service.registry().list_versions(), key=lambda e: e["created_at"], reverse=True)


@router.post("/{version_id}/activate")
def activate(version_id: str, user: dict = Depends(require_admin)):
    reg = clinical_service.registry()
    try:
        previous = reg.active(reg.get(version_id)["task"])
        entry = reg.activate(version_id, user["username"])
    except RegistryError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc))
    audit.record(user["username"], "model_activated", version_id,
                 previous=previous["version_id"] if previous else None, sha256=entry["sha256"])
    return entry
