"""Authentication routes: password sign-in for the clinical node.

The session token is set as an HttpOnly, SameSite=Strict cookie, so page scripts never see it
(SEC-09). It is also returned in the body for API clients and scripts, which send it as a
Bearer header. Repeated failed sign-ins lock the account for a while (SEC-11).
"""

import time
from typing import Dict, List

from fastapi import APIRouter, Depends, HTTPException, Response, status
from pydantic import BaseModel, Field

from backend.core import audit
from backend.core.config import settings
from backend.core.sessions import SESSION_COOKIE, authenticate, close_session, current_user, open_session

router = APIRouter(prefix="/auth", tags=["Authentication"])

MAX_FAILURES = 5
LOCKOUT_S = 15 * 60
_failures: Dict[str, List[float]] = {}  # ponytail: in-memory per process; a shared store when the API runs on several processes


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=1, max_length=128)


def _locked(username: str) -> bool:
    now = time.time()
    recent = [t for t in _failures.get(username, []) if now - t < LOCKOUT_S]
    _failures[username] = recent
    return len(recent) >= MAX_FAILURES


@router.post("/login", summary="Sign in to the clinical node with a local account")
def login(request: LoginRequest, response: Response):
    username = request.username.strip().lower()[:64]  # emails are stored lower-case
    if _locked(username):
        audit.record(username, "login_locked")
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS,
                            f"Too many failed sign-ins. Try again in {LOCKOUT_S // 60} minutes.")
    user = authenticate(username, request.password)
    if user is None:
        _failures.setdefault(username, []).append(time.time())
        audit.record(username, "login_failed")
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Incorrect username or password.")
    _failures.pop(username, None)
    token = open_session(user["id"])
    response.set_cookie(SESSION_COOKIE, token, max_age=settings.SESSION_HOURS * 3600, httponly=True,
                        secure=settings.ENVIRONMENT == "production", samesite="strict", path="/api")
    audit.record(user["username"], "login")
    return {"token": token, "user": user}


@router.post("/logout", summary="End the current session")
def logout(response: Response, user: dict = Depends(current_user)):
    close_session(user["token"])
    response.delete_cookie(SESSION_COOKIE, path="/api")
    audit.record(user["username"], "logout")
    return {"status": "signed_out"}


@router.get("/me", summary="The signed-in user")
def me(user: dict = Depends(current_user)):
    return {k: v for k, v in user.items() if k != "token"}
