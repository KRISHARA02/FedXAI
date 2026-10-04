"""Audit log endpoints (FR-19).

The super administrator reads the whole log and can verify its hash chain. A hospital administrator
reads the entries about their own hospital: actions by its staff and its Site Agent, and actions
that name the hospital.
"""

from typing import Optional

from fastapi import APIRouter, Depends, Query

from backend.core import audit
from backend.core.database import get_connection
from backend.core.permissions import has, require

router = APIRouter()


def hospital_entries(hospital_id: str, limit: int, action: Optional[str] = None) -> list:
    with get_connection() as conn:
        staff = {r["username"] for r in conn.execute("SELECT username FROM users WHERE hospital_id = ?", (hospital_id,))}
    staff.add(f"agent-{hospital_id}")
    entries = audit.recent(5000, action)
    mine = [e for e in entries
            if e["actor"] in staff or e["target"] == hospital_id or e["detail"].get("hospital_id") == hospital_id]
    return mine[:limit]


@router.get("")
def list_entries(limit: int = Query(default=100, ge=1, le=500), action: Optional[str] = None,
                 user: dict = Depends(require("audit:view_global", "audit:view_self"))):
    if has(user, "audit:view_global"):
        return audit.recent(limit, action)
    return hospital_entries(user["hospital_id"], limit, action)


@router.get("/verify")
def verify(user: dict = Depends(require("audit:view_global"))):
    return audit.verify_chain()
