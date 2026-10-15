"""Platform accounts: who may sign in, per hospital.

A hospital administrator creates and removes the clinicians of their own hospital (email + password).
The super administrator does the same for any hospital, for its administrators as well as its clinicians,
and sees every hospital's accounts.
Passwords are stored only as PBKDF2 hashes (backend.core.sessions), so nobody, the super administrator
included, can read one back; an administrator sets a new one instead.
"""

import re
from datetime import datetime, timezone
from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from backend.core import audit
from backend.core.database import get_connection
from backend.core.permissions import has, require
from backend.core.sessions import create_user, hash_password
from backend.services.consortium_service import consortium

router = APIRouter(prefix="/users", tags=["Accounts"])

EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
MIN_PASSWORD = 10


class AccountIn(BaseModel):
    email: str = Field(..., max_length=64)
    full_name: str = Field(..., min_length=1, max_length=100)
    password: str = Field(..., min_length=MIN_PASSWORD, max_length=128)
    role: Literal["CLINICIAN", "HOSPITAL_ADMIN"] = "CLINICIAN"
    hospital_id: Optional[str] = None  # super administrator only; a hospital administrator's own hospital is used


class AccountChange(BaseModel):
    active: Optional[bool] = None
    password: Optional[str] = Field(None, min_length=MIN_PASSWORD, max_length=128)


def _hospitals() -> dict:
    return {s.site_id: s.name for s in consortium.members()}


def _row(r, names: dict) -> dict:
    return {"id": r["id"], "email": r["username"], "full_name": r["full_name"], "role": r["role"],
            "hospital_id": r["hospital_id"], "hospital_name": names.get(r["hospital_id"], r["hospital_id"]),
            "active": bool(r["active"]), "created_at": r["created_at"], "created_by": r["created_by"],
            "last_sign_in": r["last_sign_in"]}


def _may_manage(user: dict, target) -> bool:
    """Hospital administrators manage their own hospital's clinicians; the super administrator manages
    every hospital's administrators and clinicians. Nobody manages themselves here (no locking yourself out)."""
    if target["id"] == user["id"] or target["role"] == "SUPER_ADMIN":
        return False
    if has(user, "user:manage_admins"):
        return True
    return target["role"] == "CLINICIAN" and target["hospital_id"] == user["hospital_id"]


@router.get("", summary="Accounts: every hospital's for the super administrator, one's own hospital's otherwise")
def list_accounts(user: dict = Depends(require("user:view_all", "user:manage_self"))):
    names = _hospitals()
    sql = ("SELECT u.*, (SELECT MAX(s.created_at) FROM sessions s WHERE s.user_id = u.id) AS last_sign_in "
           "FROM users u WHERE u.role != 'SUPER_ADMIN'")
    args: tuple = ()
    if not has(user, "user:view_all"):
        sql += " AND u.hospital_id = ?"
        args = (user["hospital_id"],)
    with get_connection() as conn:
        rows = conn.execute(sql + " ORDER BY u.hospital_id, u.role DESC, u.username", args).fetchall()
    return {"hospitals": names if has(user, "user:view_all") else {user["hospital_id"]: names.get(user["hospital_id"])},
            "accounts": [_row(r, names) for r in rows]}


@router.post("", status_code=status.HTTP_201_CREATED, summary="Give a person access to the platform")
def create_account(body: AccountIn, user: dict = Depends(require("user:manage_admins", "user:manage_self"))):
    email = body.email.strip().lower()
    if not EMAIL.match(email):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Enter a valid email address.")
    if has(user, "user:manage_admins"):
        hospital = body.hospital_id
        if hospital not in _hospitals():
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "Choose a member hospital.")
    else:
        if body.role != "CLINICIAN":
            raise HTTPException(status.HTTP_403_FORBIDDEN, "Hospital administrators can add clinicians only.")
        hospital = user["hospital_id"]
    with get_connection() as conn:
        if conn.execute("SELECT 1 FROM users WHERE username = ?", (email,)).fetchone():
            raise HTTPException(status.HTTP_409_CONFLICT, "An account with this email already exists.")
    create_user(email, body.full_name.strip(), body.role, body.password, hospital)
    with get_connection() as conn:
        conn.execute("UPDATE users SET created_by = ? WHERE username = ?", (user["username"], email))
    audit.record(user["username"], "account_created", email, role=body.role, hospital_id=hospital)
    return next(a for a in list_accounts(user)["accounts"] if a["email"] == email)


@router.patch("/{account_id}", summary="Disable, re-enable or set a new password")
def change_account(account_id: int, body: AccountChange,
                   user: dict = Depends(require("user:manage_admins", "user:manage_self"))):
    with get_connection() as conn:
        target = conn.execute("SELECT * FROM users WHERE id = ?", (account_id,)).fetchone()
        if target is None or not _may_manage(user, target):
            raise HTTPException(status.HTTP_404_NOT_FOUND, "No such account in your scope.")
        if body.active is not None:
            conn.execute("UPDATE users SET active = ? WHERE id = ?", (int(body.active), account_id))
            if not body.active:  # signed-in sessions end with the account
                conn.execute("UPDATE sessions SET ended_at = ? WHERE user_id = ? AND ended_at IS NULL",
                             (datetime.now(timezone.utc).isoformat(), account_id))
        if body.password:
            conn.execute("UPDATE users SET password_hash = ? WHERE id = ?", (hash_password(body.password), account_id))
    audit.record(user["username"], "account_changed", target["username"], hospital_id=target["hospital_id"],
                 active=body.active, password_reset=bool(body.password))
    return next(a for a in list_accounts(user)["accounts"] if a["id"] == account_id)
