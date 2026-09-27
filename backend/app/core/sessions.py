"""Login sessions for the clinical node.

Local accounts with PBKDF2-hashed passwords and random session tokens (stored
only as a SHA-256 hash). Two roles: CLINICIAN (patients and assessments) and
ADMIN (site administrator: federated training, model activation, audit).
The PRD's Keycloak/OIDC with multi-factor login is not implemented.
"""

import hashlib
import hmac
import secrets
from datetime import datetime, timedelta, timezone
from typing import Optional

from fastapi import Depends, HTTPException, Security, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from backend.app.core.config import settings
from backend.app.core.database import get_connection

_bearer = HTTPBearer(auto_error=False)
PBKDF2_ROUNDS = 200_000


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


def create_user(username: str, full_name: str, role: str, password: str) -> None:
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO users (username, full_name, role, password_hash, created_at) VALUES (?, ?, ?, ?, ?)",
            (username, full_name, role, hash_password(password), datetime.now(timezone.utc).isoformat(timespec="seconds")),
        )


def authenticate(username: str, password: str) -> Optional[dict]:
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM users WHERE username = ? AND active = 1", (username,)).fetchone()
    if row is None or not verify_password(password, row["password_hash"]):
        return None
    return {"id": row["id"], "username": row["username"], "full_name": row["full_name"], "role": row["role"]}


def open_session(user_id: int) -> str:
    token = secrets.token_urlsafe(32)
    expires = datetime.now(timezone.utc) + timedelta(hours=settings.SESSION_HOURS)
    with get_connection() as conn:
        conn.execute("DELETE FROM sessions WHERE expires_at < ?", (datetime.now(timezone.utc).isoformat(),))
        conn.execute("INSERT INTO sessions (token_hash, user_id, expires_at) VALUES (?, ?, ?)",
                     (_token_hash(token), user_id, expires.isoformat()))
    return token


def close_session(token: str) -> None:
    with get_connection() as conn:
        conn.execute("DELETE FROM sessions WHERE token_hash = ?", (_token_hash(token),))


def current_user(credentials: Optional[HTTPAuthorizationCredentials] = Security(_bearer)) -> dict:
    """FastAPI dependency: the logged-in user, or 401."""
    unauthorised = HTTPException(status.HTTP_401_UNAUTHORIZED, "Please sign in.", headers={"WWW-Authenticate": "Bearer"})
    if credentials is None:
        raise unauthorised
    with get_connection() as conn:
        row = conn.execute(
            "SELECT u.id, u.username, u.full_name, u.role, s.expires_at FROM sessions s "
            "JOIN users u ON u.id = s.user_id WHERE s.token_hash = ? AND u.active = 1",
            (_token_hash(credentials.credentials),),
        ).fetchone()
    if row is None or row["expires_at"] < datetime.now(timezone.utc).isoformat():
        raise unauthorised
    return {"id": row["id"], "username": row["username"], "full_name": row["full_name"], "role": row["role"],
            "token": credentials.credentials}


def require_admin(user: dict = Depends(current_user)) -> dict:
    if user["role"] != "ADMIN":
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Only a site administrator can do this.")
    return user
