"""Model lifecycle on the federation control plane: activation, rollback, revocation (FR-03, FR-25).

The model registry (app/ml/model_registry.py) stores the state; this service is the one path that
changes it, so every change is validated and audited the same way whoever asks: the super
administrator, the monthly scheduler or a Site Agent's automatic rollback.

Activation is a request. It succeeds only when all of these hold, otherwise it is refused and the
refusal is audited; there is no override:
    release gate      the version passed it when it was trained (no hospital worse than allowed)
    privacy           every hospital's epsilon is within the current federation policy
    revocation        the version is not on the signed revocation list
    this hospital     the version was trained or evaluated at this node's hospital (the one whose
                      clinicians it will serve), so it is never activated where it was not checked
    integrity         the file matches its SHA-256 and the federation's signature
    health check      the version loads and returns valid probabilities
"""

from typing import Optional

from backend.core import audit
from backend.core.config import settings
from ml.model_registry import RegistryError


class LifecycleError(Exception):
    """The request was refused; the message says which check failed."""


def _registry():
    from backend.services import clinical_service
    return clinical_service.registry()


def _actor(user: dict) -> tuple:
    return user["username"], user.get("role", "system")


def _report_change() -> None:
    """Site Agents report the model now in use straight away."""
    from backend.services.site_agent_service import agents
    agents.refresh()


def activation_checks(entry: dict) -> list:
    """The checks an activation request must pass, each with its result (no side effects)."""
    from backend.services.federation_service import federation

    reg = _registry()
    policy = federation.policy()
    epsilons = [m.get("epsilon") for m in entry["metrics"].get("sites", {}).values()]
    worst = max((e for e in epsilons if e is not None), default=None)
    privacy_ok = worst is not None and worst <= policy["max_epsilon"]
    checks = [
        {"check": "release_gate", "passed": entry["status"] == "released",
         "detail": "passed when trained" if entry["status"] == "released" else "Model did not pass the release gate"},
        {"check": "privacy", "passed": privacy_ok,
         "detail": f"largest hospital epsilon {worst:.2f}, policy limit {policy['max_epsilon']}" if worst is not None
         else "trained without differential privacy"},
        {"check": "revocation", "passed": not reg.is_revoked(entry["version_id"]),
         "detail": "not revoked" if not reg.is_revoked(entry["version_id"]) else "Model revoked and unavailable for activation"},
    ]
    node = settings.NODE_SITE_ID
    evaluated = set(entry["metrics"].get("sites", {})) | set(entry.get("gate", {}).get("evaluated_sites", []))
    checks.append({"check": "hospital_coverage", "passed": node in evaluated,
                   "detail": f"evaluated at {node}" if node in evaluated else
                   f"Model was never trained or evaluated at {node}, where it would be used"})
    signature = reg.signature_status(entry)
    checks.append({"check": "signature", "passed": signature.startswith("verified"), "detail": signature})
    if all(c["passed"] for c in checks):
        try:
            reg.health_check(entry["version_id"])
            checks.append({"check": "health", "passed": True, "detail": "loads and returns valid probabilities"})
        except RegistryError as exc:
            checks.append({"check": "health", "passed": False, "detail": str(exc)})
    return checks


def activate(version_id: str, user: dict) -> dict:
    reg = _registry()
    actor, role = _actor(user)
    try:
        entry = reg.get(version_id)
    except RegistryError as exc:
        raise LifecycleError(str(exc))
    checks = activation_checks(entry)
    failed = [c for c in checks if not c["passed"]]
    previous = reg.active(entry["task"])
    if failed:
        audit.record(actor, "model_activation_rejected", version_id, role=role, result="rejected",
                     reason="; ".join(f"{c['check']}: {c['detail']}" for c in failed))
        raise LifecycleError(f"{version_id} cannot be activated: " + "; ".join(c["detail"] for c in failed))
    try:
        activated = reg.activate(version_id, actor)
    except RegistryError as exc:
        audit.record(actor, "model_activation_rejected", version_id, role=role, result="rejected", reason=str(exc))
        raise LifecycleError(str(exc))
    audit.record(actor, "model_activated", version_id, role=role, result="activated",
                 previous=previous["version_id"] if previous else None, sha256=activated["sha256"],
                 checks=[c["check"] for c in checks])
    _report_change()
    return activated


def rollback(task: str, user: dict, reason: str) -> Optional[dict]:
    """Withdraw the active version and restore the one before it. Returns the restored entry or None."""
    reg = _registry()
    actor, role = _actor(user)
    failed = reg.active(task)
    if failed is None:
        raise LifecycleError(f"No active {task} model to roll back")
    restored = reg.rollback(task, actor, reason)
    audit.record(actor, "model_rolled_back", failed["version_id"], role=role, task=task, reason=reason,
                 old_version=failed["version_id"], restored=restored["version_id"] if restored else None)
    _report_change()
    return restored


def revoke(version_id: str, user: dict, reason: str) -> dict:
    """The version is no longer trusted anywhere. If it is active, the previous trusted version is
    restored first (audited as a rollback); then the signed revocation is published."""
    reg = _registry()
    actor, role = _actor(user)
    try:
        entry = reg.get(version_id)
    except RegistryError as exc:
        raise LifecycleError(str(exc))
    if reg.is_revoked(version_id):
        raise LifecycleError(f"{version_id} is already revoked")
    restored = None
    if entry["active"]:
        restored = rollback(entry["task"], user, f"Revoked: {reason}")
    try:
        revoked = reg.revoke(version_id, actor, reason)
    except RegistryError as exc:
        raise LifecycleError(str(exc))
    audit.record(actor, "model_revoked", version_id, role=role, reason=reason, sha256=entry["sha256"],
                 was_active=entry["active"], restored=restored["version_id"] if restored else None)
    _report_change()
    return {"revoked": revoked, "restored": restored}
