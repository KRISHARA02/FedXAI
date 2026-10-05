"""Federation control plane endpoints: Site Agent heartbeats, federation policy, the public signing key
and the signed revocation list."""

from typing import Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Request, status
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from backend.core import audit
from backend.core.permissions import require
from backend.core.sessions import current_user
from backend.services import clinical_service
from backend.services.federation_service import federation
from ml.federated.egress import EgressViolation
from ml.signing import FederationKeys

router = APIRouter()


def site_agent(request: Request, x_fedxai_agent: Optional[str] = Header(default=None)) -> dict:
    """Authenticate a Site Agent service identity: its hospital id header plus that hospital's agent token.

    The identity is the hospital the token was issued to; an agent can never act for another hospital."""
    auth = request.headers.get("authorization", "")
    token = auth[7:] if auth.lower().startswith("bearer ") else None
    site_id = federation.identify_agent(x_fedxai_agent, token)
    if site_id is None:
        audit.record(f"agent-{(x_fedxai_agent or 'unknown')[:40]}", "agent_identity_rejected", x_fedxai_agent,
                     role="SITE_AGENT", reason="unknown agent or wrong token")
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Unknown Site Agent or wrong token.")
    return {"username": f"agent-{site_id}", "role": "SITE_AGENT", "hospital_id": site_id}


@router.post("/heartbeat")
def heartbeat(payload: dict, agent: dict = Depends(site_agent)):
    """A Site Agent reports its operational status. Only the egress allow-list's heartbeat fields are accepted."""
    try:
        return federation.receive_heartbeat(agent["hospital_id"], payload, via="api")
    except EgressViolation as exc:
        raise HTTPException(422, f"Blocked by the egress guard: {exc}")
    except PermissionError as exc:
        raise HTTPException(status.HTTP_403_FORBIDDEN, str(exc))


@router.get("/revocations")
def revocations(user: dict = Depends(current_user)):
    """The signed revocation list. Each record carries the federation's signature, so a hospital can check it."""
    return clinical_service.registry().revocations()


@router.get("/agent/revocations")
def agent_revocations(agent: dict = Depends(site_agent)):
    return clinical_service.registry().revocations()


@router.get("/public-key", response_class=PlainTextResponse)
def public_key():
    """The federation's public signing key (PEM). Public by design: it can only verify, never sign."""
    keys = clinical_service.registry().keys
    return FederationKeys.public_pem(keys.public).decode()


@router.get("/policy")
def get_policy(user: dict = Depends(require("federation:view", "hospital:view_self"))):
    from backend.services.federation_service import PLATFORM_LIMITS
    from backend.services.site_agent_service import POLICY
    from ml.federated.site_agent import policy_dict

    return {"policy": federation.policy(), "platform_limits": PLATFORM_LIMITS, "site_agent": policy_dict(POLICY)}


class PolicyIn(BaseModel):
    max_epsilon: Optional[float] = Field(default=None, gt=0)
    gate_tolerance: Optional[float] = Field(default=None, gt=0)
    auto_activate_scheduled: Optional[bool] = None


@router.put("/policy")
def update_policy(body: PolicyIn, user: dict = Depends(require("federation:policy"))):
    changes = {k: v for k, v in body.model_dump().items() if v is not None}
    try:
        return federation.update_policy(changes, user)
    except ValueError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc))
