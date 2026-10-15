"""Roles, permissions and hospital scope (who may do what, and for which hospital).

Four roles:
    SUPER_ADMIN     human, platform governance; belongs to no hospital and never sees patient records
    HOSPITAL_ADMIN  human, administers one hospital's node: Site Agent, training participation, local reports
    CLINICIAN       human, clinical work at one hospital
    SITE_AGENT      service identity of one hospital's Site Agent (token, not password; see federation route)

Routes depend on permissions, not on role names, so the role -> permission table below is the single
place to change who may do what. A user's hospital comes from the server-side account record, never
from the request. Patient records live in this node's database, which belongs to one hospital
(settings.NODE_SITE_ID): clinical endpoints are open only to clinicians of that hospital.
"""

from typing import Dict, FrozenSet, Optional

from fastapi import Depends, HTTPException, status

from backend.core.config import settings
from backend.core.sessions import current_user

ROLES = ("SUPER_ADMIN", "HOSPITAL_ADMIN", "CLINICIAN", "SITE_AGENT")
ROLE_LABELS = {"SUPER_ADMIN": "Super administrator", "HOSPITAL_ADMIN": "Hospital administrator",
               "CLINICIAN": "Clinician", "SITE_AGENT": "Site Agent"}

PERMISSIONS: Dict[str, FrozenSet[str]] = {
    "SUPER_ADMIN": frozenset({
        "hospital:create", "hospital:disable", "hospital:view_all", "federation:view", "federation:policy",
        "training:start", "training:view_all", "model:view_global", "model:activate", "model:rollback",
        "model:revoke", "report:view_global", "audit:view_global", "agent:view_all",
        "user:view_all", "user:manage_admins",
    }),
    "HOSPITAL_ADMIN": frozenset({
        "hospital:view_self", "agent:view_self", "agent:manage_self", "training:view_self",
        "training:participate_self", "training:pause_self", "model:view_self", "model:evaluate_self",
        "report:view_self", "audit:view_self", "user:manage_self",
    }),
    "CLINICIAN": frozenset({
        "patient:view_self", "assessment:create", "assessment:view_self", "explanation:view",
        "report:view_clinical", "model:view_active",
    }),
    "SITE_AGENT": frozenset({
        "training:execute", "model:evaluate", "metrics:submit", "heartbeat:submit", "health:submit",
        "readiness:report", "drift:report",
    }),
}


def permissions_of(role: str) -> FrozenSet[str]:
    return PERMISSIONS.get(role, frozenset())


def has(user: dict, permission: str) -> bool:
    return permission in permissions_of(user.get("role", ""))


def require(*permissions: str):
    """FastAPI dependency: the signed-in user holds at least one of `permissions`, otherwise 403."""
    def dependency(user: dict = Depends(current_user)) -> dict:
        if not any(has(user, p) for p in permissions):
            raise HTTPException(status.HTTP_403_FORBIDDEN, "Your role does not allow this.")
        return user
    return dependency


def require_node_clinician(user: dict = Depends(current_user)) -> dict:
    """Patient records are this node's hospital's: only its clinicians may read or change them."""
    if not has(user, "patient:view_self"):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Only clinicians can open patient records.")
    if user.get("hospital_id") != settings.NODE_SITE_ID:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Patient records of this hospital are not available to your account.")
    return user


def scope_site(user: dict, site_id: str, manage: bool = False) -> None:
    """Raise 403 unless the user may see (or, with `manage`, operate) this hospital.

    The super administrator sees every hospital but does not operate a hospital's Site Agent or its
    participation: those stay with that hospital's administrator.
    """
    if not manage and has(user, "hospital:view_all"):
        return
    own = user.get("hospital_id")
    permission = "agent:manage_self" if manage else "hospital:view_self"
    if own is None or own != site_id or not has(user, permission):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "This hospital is outside your account's scope.")


def visible_site(user: dict) -> Optional[str]:
    """None when the user sees all hospitals, otherwise the one hospital they may see."""
    return None if has(user, "hospital:view_all") else user.get("hospital_id")
