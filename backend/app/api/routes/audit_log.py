"""Audit log endpoints (FR-19)."""

from typing import Optional

from fastapi import APIRouter, Depends, Query

from backend.app.core import audit
from backend.app.core.sessions import require_admin

router = APIRouter()


@router.get("")
def list_entries(limit: int = Query(default=100, ge=1, le=500), action: Optional[str] = None,
                 user: dict = Depends(require_admin)):
    return audit.recent(limit, action)


@router.get("/verify")
def verify(user: dict = Depends(require_admin)):
    return audit.verify_chain()
