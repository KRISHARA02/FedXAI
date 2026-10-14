"""Model registry endpoints (FR-03, FR-25): versions, activation, rollback and revocation.

What each role sees:
    super administrator     every version, every hospital's evaluation, signature and revocation status
    hospital administrator  every version, but only their own hospital's evaluation and validation
    clinician               the active versions, with the consortium summary only
Changes go through backend.services.lifecycle_service, which validates and audits them; there is no
direct way to mark a version active.
"""

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Path, status
from pydantic import BaseModel, Field

from backend.core.permissions import has, require
from backend.services import clinical_service, lifecycle_service
from ml.model_registry import RegistryError

router = APIRouter()
VERSION_ID = Path(..., pattern=r"^(progression|staging|unified)-v\d{1,4}(\.\d{1,4})?$")


def _stage(entry: dict, revoked: bool) -> str:
    if revoked:
        return "REVOKED"
    if entry["status"] == "rejected":
        return "REJECTED"
    if entry["active"]:
        return "ACTIVE"
    if entry.get("withdrawn"):
        return "WITHDRAWN"
    return "RELEASED"


def _hospital_validation(entry: dict) -> dict:
    """Per hospital: did its held-out score stay within the gate tolerance of the version active at the time?"""
    result = {}
    checks = {c["check"].split(" ")[0]: c for c in entry.get("gate", {}).get("checks", [])}
    left_out = [c["check"].split(" ")[0] for c in entry.get("gate", {}).get("checks", []) if c["check"].endswith("(did not train)")]
    for site_id in list(entry["metrics"].get("sites", {})) + left_out:
        check = checks.get(site_id)
        if check is None:
            result[site_id] = {"status": "baseline", "detail": "no version was in use to compare with when this one was trained"}
        else:
            result[site_id] = {"status": "passed" if check["passed"] else "failed", "detail": check["detail"]}
    return result


def _view(entry: dict, user: dict, reg, revoked: set) -> dict:
    view = {**entry, "lifecycle": _stage(entry, entry["version_id"] in revoked),
            "revoked": entry["version_id"] in revoked, "signature_status": reg.signature_status(entry),
            "hospital_validation": _hospital_validation(entry)}
    if has(user, "model:view_global"):
        return view
    own = user.get("hospital_id")
    if has(user, "model:view_self"):  # hospital administrator: own hospital's local results only
        sites = entry["metrics"].get("sites", {})
        view["metrics"] = {**entry["metrics"], "sites": {own: sites[own]} if own in sites else {}}
        view["hospital_validation"] = {k: v for k, v in view["hospital_validation"].items() if k == own}
        view["participated"] = own in sites
        if entry.get("gate"):  # other hospitals' gate checks carry their scores
            view["gate"] = {**entry["gate"], "checks": [c for c in entry["gate"]["checks"]
                                                        if c["check"].startswith(own or "-") or not c["check"].startswith("hospital_")]}
        return view
    # clinician: what is in use, summarised for the whole consortium
    view["metrics"] = {**entry["metrics"], "sites": {}}
    view["hospital_validation"] = {}
    view["gate"] = {"passed": entry.get("gate", {}).get("passed"), "checks": [], "compared_with": None}
    return view


@router.get("")
def list_versions(user: dict = Depends(require("model:view_global", "model:view_self", "model:view_active"))):
    reg = clinical_service.registry()
    revoked = reg.revoked_ids()
    entries = reg.list_versions()
    if not (has(user, "model:view_global") or has(user, "model:view_self")):
        entries = [e for e in entries if e["active"]]
    return sorted((_view(e, user, reg, revoked) for e in entries), key=lambda e: e["created_at"], reverse=True)


@router.get("/{version_id}/activation-checks")
def activation_checks(version_id: str = VERSION_ID, user: dict = Depends(require("model:activate"))):
    """What an activation request would be checked against, before it is made."""
    try:
        return lifecycle_service.activation_checks(clinical_service.registry().get(version_id))
    except RegistryError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc))


@router.post("/{version_id}/activate")
def activate(version_id: str = VERSION_ID, user: dict = Depends(require("model:activate"))):
    try:
        return lifecycle_service.activate(version_id, user)
    except lifecycle_service.LifecycleError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc))


class ReasonIn(BaseModel):
    reason: str = Field(..., min_length=3, max_length=500)


@router.post("/rollback/{task}")
def rollback(task: Literal["unified", "progression", "staging"], body: ReasonIn, user: dict = Depends(require("model:rollback"))):
    """Withdraw the active version of a task (for example after it failed in use) and restore the previous one."""
    reg = clinical_service.registry()
    active = reg.active(task)
    if active is None:
        raise HTTPException(status.HTTP_409_CONFLICT, f"No active {task} model to roll back")
    if not any(e["status"] == "released" and not e.get("withdrawn") and not reg.is_revoked(e["version_id"])
               and e["version"] < active["version"] for e in reg.list_versions(task)):
        raise HTTPException(status.HTTP_409_CONFLICT, f"{active['version_id']} has no earlier released version to restore")
    try:
        restored = lifecycle_service.rollback(task, user, body.reason.strip())
    except (lifecycle_service.LifecycleError, RegistryError) as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc))
    return {"withdrawn": reg.get(active["version_id"]), "restored": restored}


@router.post("/{version_id}/revoke")
def revoke(body: ReasonIn, version_id: str = VERSION_ID, user: dict = Depends(require("model:revoke"))):
    """Stop trusting a version everywhere. An active version is replaced by the previous trusted one first."""
    try:
        return lifecycle_service.revoke(version_id, user, body.reason.strip())
    except lifecycle_service.LifecycleError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc))
