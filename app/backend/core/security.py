"""Hospital client tokens for the gRPC federation transport (app/ml/federated/transport).

Tokens come only from the environment (CLIENT_TOKENS_JSON, e.g. {"client_1": "<long random>"});
none are built into the code (SEC-04). A client is accepted only when its token matches its own
registered token exactly, compared in constant time (SEC-03). No token, no access.
"""

import hmac
from typing import Optional

from backend.core.config import settings


def validate_client_credentials(client_id: str, token: Optional[str]) -> bool:
    expected = settings.CLIENT_TOKENS.get(client_id)
    return bool(expected and token) and hmac.compare_digest(expected.encode(), token.encode())
