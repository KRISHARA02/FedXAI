"""Login sessions for the clinical node.

Local accounts with PBKDF2-hashed passwords and random session tokens (stored
only as a SHA-256 hash). Roles and what each may do are in backend.core.permissions: SUPER_ADMIN
(federation governance, no hospital), HOSPITAL_ADMIN and CLINICIAN (both tied to one hospital).
The PRD's Keycloak/OIDC with multi-factor login is not implemented.
"""

import hashlib
import hmac
import secrets
from datetime import datetime, timedelta, timezone
from typing import Optional

from fastapi import Depends, HTTPException, Request, Security, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from backend.core.config import settings
from backend.core.database import get_connection

_bearer = HTTPBearer(auto_error=False)
SESSION_COOKIE = "fedxai_session"  # HttpOnly: the browser sends it, page scripts cannot read it
PBKDF2_ROUNDS = 200_000
HISTORY_DAYS = 30  # finished sessions are kept this long for the admin's sign-in activity
TOUCH_EVERY_S = 60  # last_seen_at is refreshed at most this often
ONLINE_WITHIN_S = 300  # a session seen this recently counts as online


def hash_password(password: str, salt: Optional[str] = None) -> str:
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), PBKDF2_ROUNDS).hex()
    return f"pbkdf2_sha256${PBKDF2_ROUNDS}${salt}${digest}"


def verify_password(password: str, stored: str) -> bool:
    try:
        _, rounds, salt, digest = stored.split("$")
    except ValueError:
        return False
    candidate = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), int(rounds)).hex()
    return hmac.compare_digest(candidate, digest)


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def create_user(username: str, full_name: str, role: str, password: str, hospital_id: Optional[str] = None) -> None:
    """SUPER_ADMIN has no hospital; every other human role belongs to exactly one."""
    if (role == "SUPER_ADMIN") != (hospital_id is None):
        raise ValueError("A super administrator has no hospital; hospital administrators and clinicians need one")
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO users (username, full_name, role, password_hash, created_at, hospital_id) VALUES (?, ?, ?, ?, ?, ?)",
            (username, full_name, role, hash_password(password), datetime.now(timezone.utc).isoformat(timespec="seconds"), hospital_id),
        )


def _public(row) -> dict:
    from backend.core.permissions import permissions_of  # permissions imports this module
    return {"id": row["id"], "username": row["username"], "full_name": row["full_name"], "role": row["role"],
            "hospital_id": row["hospital_id"], "permissions": sorted(permissions_of(row["role"]))}


def authenticate(username: str, password: str) -> Optional[dict]:
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM users WHERE username = ? AND active = 1", (username,)).fetchone()
    if row is None or not verify_password(password, row["password_hash"]):
        return None
    return _public(row)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def open_session(user_id: int) -> str:
    token = secrets.token_urlsafe(32)
    now = _now()
    expires = now + timedelta(hours=settings.SESSION_HOURS)
    with get_connection() as conn:
        conn.execute("DELETE FROM sessions WHERE expires_at < ?", ((now - timedelta(days=HISTORY_DAYS)).isoformat(),))
        conn.execute("INSERT INTO sessions (token_hash, user_id, expires_at, created_at, last_seen_at) VALUES (?, ?, ?, ?, ?)",
                     (_token_hash(token), user_id, expires.isoformat(), now.isoformat(), now.isoformat()))
    return token


def close_session(token: str) -> None:
    """Sign out. The row is kept (without the token) as sign-in history."""
    with get_connection() as conn:
        conn.execute("UPDATE sessions SET ended_at = ? WHERE token_hash = ? AND ended_at IS NULL",
                     (_now().isoformat(), _token_hash(token)))


def session_activity(limit: int = 25) -> list:
    """Recent sign-ins, newest first: who, when, how long, and whether they are still online."""
    now = _now()
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT u.username, u.full_name, u.role, u.hospital_id, s.created_at, s.last_seen_at, s.ended_at, s.expires_at "
            "FROM sessions s JOIN users u ON u.id = s.user_id WHERE s.created_at IS NOT NULL "
            "ORDER BY s.created_at DESC LIMIT ?", (limit,),
        ).fetchall()
    result = []
    for r in rows:
        started = datetime.fromisoformat(r["created_at"])
        last_seen = datetime.fromisoformat(r["last_seen_at"] or r["created_at"])
        expires = datetime.fromisoformat(r["expires_at"])
        if r["ended_at"]:
            state, end = "signed out", datetime.fromisoformat(r["ended_at"])
        elif expires < now:
            state, end = "expired", min(last_seen, expires)
        else:
            state = "online" if (now - last_seen).total_seconds() <= ONLINE_WITHIN_S else "idle"
            end = now if state == "online" else last_seen
        result.append({
            "username": r["username"], "full_name": r["full_name"], "role": r["role"], "hospital_id": r["hospital_id"],
            "signed_in_at": r["created_at"], "last_active_at": last_seen.isoformat(timespec="seconds"),
            "signed_out_at": r["ended_at"], "state": state,
            "duration_s": max(0, int((end - started).total_seconds())),
        })
    return result


def current_user(request: Request, credentials: Optional[HTTPAuthorizationCredentials] = Security(_bearer)) -> dict:
    """FastAPI dependency: the logged-in user (session cookie or Bearer token), or 401."""
    unauthorised = HTTPException(status.HTTP_401_UNAUTHORIZED, "Please sign in.", headers={"WWW-Authenticate": "Bearer"})
    token = credentials.credentials if credentials else request.cookies.get(SESSION_COOKIE)
    if not token:
        raise unauthorised
    with get_connection() as conn:
        row = conn.execute(
            "SELECT u.id, u.username, u.full_name, u.role, u.hospital_id, s.expires_at FROM sessions s "
            "JOIN users u ON u.id = s.user_id WHERE s.token_hash = ? AND s.ended_at IS NULL AND u.active = 1",
            (_token_hash(token),),
        ).fetchone()
        if row is None or row["expires_at"] < _now().isoformat():
            raise unauthorised
        now = _now()
        conn.execute("UPDATE sessions SET last_seen_at = ? WHERE token_hash = ? AND (last_seen_at IS NULL OR last_seen_at < ?)",
                     (now.isoformat(), _token_hash(token), (now - timedelta(seconds=TOUCH_EVERY_S)).isoformat()))
    return {**_public(row), "token": token}


def require_admin(user: dict = Depends(current_user)) -> dict:
    """Federation-wide administration (training, hospitals, remote cycles): the super administrator.
    Kept for the routes that predate backend.core.permissions; new routes use permissions.require."""
    if user["role"] != "SUPER_ADMIN":
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Only the super administrator can do this.")
    return user
