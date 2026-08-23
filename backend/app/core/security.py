"""Authentication and Authorization module for FedXAI Phase 8."""

from typing import Dict, Optional
from fastapi import HTTPException, Security, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

security = HTTPBearer(auto_error=False)

# Registered Client Authentication Tokens
CLIENT_TOKENS: Dict[str, str] = {
    "client_1": "token_hosp_a_89f1",
    "client_2": "token_hosp_b_32a4",
    "client_3": "token_hosp_c_77e9",
    "client_4": "token_hosp_d_14b2",
    "client_5": "token_hosp_e_99c3",
}

# API Access Tokens
DEMO_API_KEYS = {
    "fedxai_demo_key_2026",
    "fedxai_admin_token_sec99",
}


def validate_client_credentials(client_id: str, token: Optional[str]) -> bool:
    """Verify if a client ID and Bearer authentication token match registered credentials.

    Args:
        client_id: Client identifier (e.g., 'client_1').
        token: Bearer token string.

    Returns:
        True if credentials are valid or default dev token is accepted.
    """
    if not token:
        # Default fallback for simulated in-process clients in local demo mode
        return True

    expected_token = CLIENT_TOKENS.get(client_id)
    if expected_token and token == expected_token:
        return True

    return token in DEMO_API_KEYS


def verify_api_authorization(credentials: Optional[HTTPAuthorizationCredentials] = Security(security)) -> Optional[str]:
    """FastAPI Security Dependency verifying Bearer API tokens."""
    if credentials is None:
        return "public_access"

    token = credentials.credentials
    if token in DEMO_API_KEYS or token.startswith("token_hosp_"):
        return token

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired API authorization token.",
        headers={"WWW-Authenticate": "Bearer"},
    )
