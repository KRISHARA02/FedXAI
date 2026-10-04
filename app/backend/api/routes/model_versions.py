"""Model registry endpoints (FR-03, FR-25): list versions, activate, roll back."""

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from backend.core import audit
from backend.core.sessions import current_user, require_admin
from backend.services import clinical_service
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


class RollbackIn(BaseModel):
    reason: str = Field(..., min_length=3, max_length=500)


@router.post("/rollback/{task}")
def rollback(task: Literal["progression", "staging"], body: RollbackIn, user: dict = Depends(require_admin)):
    """Withdraw the active version of a task (for example after it failed in use) and restore the previous one."""
    reg = clinical_service.registry()
    active = reg.active(task)
    if active is None:
        raise HTTPException(status.HTTP_409_CONFLICT, f"No active {task} model to roll back")
    if not any(e["status"] == "released" and not e.get("withdrawn") and e["version"] < active["version"]
               for e in reg.list_versions(task)):
        raise HTTPException(status.HTTP_409_CONFLICT, f"{active['version_id']} has no earlier released version to restore")
    try:
        restored = clinical_service.rollback_model(task, user["username"], body.reason.strip())
    except RegistryError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc))
    return {"withdrawn": reg.get(active["version_id"]), "restored": restored}
