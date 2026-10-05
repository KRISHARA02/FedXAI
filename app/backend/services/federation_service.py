"""Federation control plane: federation-wide policy, Site Agent heartbeats and site health.

The federation is a system, not a person. The super administrator changes policy through it, and
it enforces the platform's fixed limits: a policy can make the release gate and the privacy budget
stricter, never looser. Heartbeats are the only thing a Site Agent reports here, and each one has
passed the egress allow-list (operational statuses only, never patient data).

Stored under data/federation/: policy.json and heartbeats.json (the latest heartbeat per hospital).
Model lifecycle state (released, active, withdrawn, revoked) stays in the model registry
(app/ml/model_registry.py), which remains the only authority for it.
"""

import hmac
import json
import os
import threading
from datetime import datetime, timedelta, timezone
from typing import Dict, Optional

from backend.core import audit
from backend.core.config import settings
from ml.federated.egress import EgressViolation, check_payload
from ml.federated.federation import FederationConfig

# Platform limits the policy can only tighten (PRD: epsilon <= 5; release-gate tolerance 0.02).
PLATFORM_LIMITS = {"max_epsilon": FederationConfig.max_epsilon, "gate_tolerance": FederationConfig.gate_tolerance}
DEFAULT_POLICY = {**PLATFORM_LIMITS, "auto_activate_scheduled": True}


def _now() -> datetime:
    return datetime.now(timezone.utc)


class FederationService:
    def __init__(self) -> None:
        self._lock = threading.Lock()

    @property
    def root(self) -> str:
        path = os.path.join(settings.DATA_DIR, "federation")
        os.makedirs(path, exist_ok=True)
        return path

    def _read(self, name: str, default):
        path = os.path.join(self.root, name)
        if not os.path.exists(path):
            return default
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    def _write(self, name: str, data) -> None:
        path = os.path.join(self.root, name)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, path)

    # --- policy -------------------------------------------------------------------------------
    def policy(self) -> dict:
        return {**DEFAULT_POLICY, **self._read("policy.json", {})}

    def update_policy(self, changes: Dict[str, object], user: dict) -> dict:
        for key, limit in PLATFORM_LIMITS.items():
            if key in changes and not (0 < float(changes[key]) <= limit):
                raise ValueError(f"{key} must be above 0 and at most {limit} (platform limit); a policy can only tighten it")
        unknown = set(changes) - set(DEFAULT_POLICY)
        if unknown:
            raise ValueError(f"Unknown policy settings: {', '.join(sorted(unknown))}")
        with self._lock:
            before = self.policy()
            after = {**before, **changes}
            self._write("policy.json", after)
        audit.record(user["username"], "federation_policy_changed", None, role=user["role"],
                     before={k: before[k] for k in changes}, after={k: after[k] for k in changes})
        return after

    # --- Site Agent identity and heartbeats ---------------------------------------------------------
    @staticmethod
    def identify_agent(site_id: Optional[str], token: Optional[str]) -> Optional[str]:
        """The hospital a Site Agent token belongs to, or None. Constant-time comparison."""
        expected = settings.AGENT_TOKENS.get(site_id or "")
        if expected and token and hmac.compare_digest(expected.encode(), token.encode()):
            return site_id
        return None

    def receive_heartbeat(self, site_id: str, payload: dict, via: str) -> dict:
        """Accept a heartbeat from `site_id`'s agent. Raises EgressViolation for anything off the allow-list
        and PermissionError when the payload names another hospital."""
        try:
            check_payload(payload)
        except EgressViolation as exc:
            audit.record(f"agent-{site_id}", "egress_blocked", site_id, role="SITE_AGENT", hospital_id=site_id,
                         payload="heartbeat", reason=str(exc))
            raise
        if payload["site_id"] != site_id:
            audit.record(f"agent-{site_id}", "agent_identity_rejected", payload["site_id"], role="SITE_AGENT",
                         hospital_id=site_id, reason="heartbeat for another hospital")
            raise PermissionError("A Site Agent can only report for its own hospital")
        with self._lock:
            beats = self._read("heartbeats.json", {})
            previous = beats.get(site_id, {}).get("payload", {})
            beats[site_id] = {"received_at": _now().isoformat(timespec="seconds"), "via": via, "payload": payload}
            self._write("heartbeats.json", beats)
        self._audit_changes(site_id, previous, payload)
        return self.directive(site_id)

    @staticmethod
    def _audit_changes(site_id: str, previous: dict, payload: dict) -> None:
        """Status changes become audit events; an unchanged heartbeat does not."""
        actor = payload["agent_id"]
        common = {"role": "SITE_AGENT", "hospital_id": site_id}
        if payload["data_readiness_status"] != previous.get("data_readiness_status"):
            audit.record(actor, "data_readiness_changed", site_id, **common, status=payload["data_readiness_status"],
                         issues=payload["readiness_issues"])
        if payload["drift_status"] == "alert" and (previous.get("drift_status") != "alert"
                                                   or payload["drift_features"] != previous.get("drift_features")):
            audit.record(actor, "drift_detected", site_id, **common, signals=payload["drift_signals"],
                         features=payload["drift_features"])
        elif payload["drift_status"] != "alert" and previous.get("drift_status") == "alert":
            audit.record(actor, "drift_cleared", site_id, **common)

    def directive(self, site_id: str) -> dict:
        """What the federation tells an agent in reply: its participation and the revoked versions."""
        from backend.services import clinical_service
        from backend.services.consortium_service import consortium

        state = consortium.hospital_state(site_id)
        return {"participation": state["participation"], "skip_next_round": bool(state["skip_next_round"]),
                "automation_enabled": state["automation_enabled"],
                "revoked_versions": [r["version_id"] for r in clinical_service.registry().revocations()]}

    def agent_status(self, site_id: str) -> dict:
        """Federation view of a hospital's Site Agent, from its latest heartbeat."""
        beat = self._read("heartbeats.json", {}).get(site_id)
        if beat is None:
            return {"state": "never_reported", "last_heartbeat": None, "heartbeat": None}
        stale_after = timedelta(seconds=max(2 * settings.AGENT_INTERVAL_S, 600))
        received = datetime.fromisoformat(beat["received_at"])
        state = "online" if _now() - received <= stale_after else "stale"
        return {"state": state, "last_heartbeat": beat["received_at"], "via": beat["via"], "heartbeat": beat["payload"]}


federation = FederationService()
