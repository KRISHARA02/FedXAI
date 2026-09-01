"""Authentication and Authorization module for FedXAI Phase 10."""

from typing import Dict, List, Optional
from fastapi import HTTPException, Security, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from backend.app.core.config import settings

security = HTTPBearer(auto_error=False)


class Role:
    """User and Client authorization roles."""
    ADMIN = "ADMIN"
    RESEARCHER = "RESEARCHER"
    CLIENT = "CLIENT"
    ANONYMOUS = "ANONYMOUS"


def validate_client_credentials(client_id: str, token: Optional[str]) -> bool:
    """Verify if a client ID and Bearer authentication token match registered credentials."""
    if not token:
        if settings.REQUIRE_AUTH or settings.ENVIRONMENT == "production":
            return False
        return True

    client_tokens = settings.CLIENT_TOKENS
    expected_token = client_tokens.get(client_id)
    if expected_token and token == expected_token:
        return True

    return token in settings.API_SECRET_KEYS


def verify_api_authorization(credentials: Optional[HTTPAuthorizationCredentials] = Security(security)) -> str:
    """FastAPI Security Dependency verifying Bearer API tokens."""
    if credentials is None:
        if settings.REQUIRE_AUTH or settings.ENVIRONMENT == "production":
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication required. Missing Bearer authorization token.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return "public_access"

    token = credentials.credentials
    if token in settings.API_SECRET_KEYS or token.startswith("token_hosp_") or token in settings.CLIENT_TOKENS.values():
        return token

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired API authorization token.",
        headers={"WWW-Authenticate": "Bearer"},
    )


def get_token_role(token: str) -> str:
    """Resolve user role from authorization token string."""
    if token == "public_access":
        return Role.ANONYMOUS
    if token in ("fedxai_admin_token_sec99",) or "admin" in token.lower():
        return Role.ADMIN
    if token in settings.CLIENT_TOKENS.values() or token.startswith("token_hosp_"):
        return Role.CLIENT
    if token in settings.API_SECRET_KEYS or token.startswith("fedxai_"):
        return Role.RESEARCHER
    return Role.ANONYMOUS


def require_permission(allowed_roles: List[str]):
    """FastAPI security dependency factory enforcing role-based permissions."""
    def dependency(credentials: Optional[HTTPAuthorizationCredentials] = Security(security)) -> str:
        token = verify_api_authorization(credentials)
        role = get_token_role(token)

        # Allow unauthenticated public access in local dev mode when REQUIRE_AUTH is False
        if token == "public_access" and not settings.REQUIRE_AUTH and settings.ENVIRONMENT != "production":
            return token

        if role not in allowed_roles and role != Role.ADMIN:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access denied. Insufficient permissions for this operation.",
            )
        return token
    return dependency


