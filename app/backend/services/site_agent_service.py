"""Runs each hospital's FedXAI Site Agent (app/ml/federated/site_agent.py) on this node.

In this deployment the other hospitals are simulated in the same process, so their agents run here
too; each one only reads its own hospital's records. What an agent keeps stays with its hospital
(data/agents/<hospital>/: the input profile saved at the last training and the latest detailed
check). What it reports is the heartbeat, which goes to the federation through the egress guard.
A real remote hospital runs the same checks and posts its heartbeat to POST /api/federation/heartbeat
with its agent token.
"""

import json
import os
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Dict, Optional

from backend.core import audit
from backend.core.config import settings
from backend.core.database import get_connection
from ml.data.cohort import load_site_records
from ml.federated import site_agent

POLICY = site_agent.AgentPolicy()
RECENT_DAYS = 30  # prediction and feedback drift compare the last 30 days with the 30 before


def _agent_dir(site_id: str) -> str:
    path = os.path.join(settings.DATA_DIR, "agents", site_id)
    os.makedirs(path, exist_ok=True)
    return path


def _read(site_id: str, name: str) -> Optional[dict]:
    path = os.path.join(_agent_dir(site_id), name)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _write(site_id: str, name: str, data: dict) -> None:
    with open(os.path.join(_agent_dir(site_id), name), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def _node_signals() -> tuple:
    """Prediction and clinician-feedback trends from this node's own assessments (its hospital only)."""
    now = datetime.now(timezone.utc)
    recent_from = (now - timedelta(days=RECENT_DAYS)).isoformat()
    earlier_from = (now - timedelta(days=2 * RECENT_DAYS)).isoformat()
    with get_connection() as conn:
        rows = conn.execute("SELECT created_at, result_json, feedback, feedback_at FROM assessments WHERE created_at >= ?",
                            (earlier_from,)).fetchall()
    risks = {"earlier": [], "recent": []}
    feedback = {"total": 0, "disagree": 0}
    for r in rows:
        result = json.loads(r["result_json"]).get("results", {}).get("progression")
        period = "recent" if r["created_at"] >= recent_from else "earlier"
        if result and result.get("risk") is not None:
            risks[period].append(result["risk"])
        if r["feedback"] and (r["feedback_at"] or "") >= recent_from:
            feedback["total"] += 1
            feedback["disagree"] += r["feedback"] == "disagree"
    # A trend needs patients in both periods; a handful of assessments says nothing.
    enough = all(len(v) >= POLICY.drift_min_feedback for v in risks.values())
    predictions = {k: site_agent.mean_or_none(v) for k, v in risks.items()} if enough else None
    return predictions, feedback


class SiteAgentService:
    def __init__(self) -> None:
        self._started = False

    def check(self, site_id: str) -> dict:
        """Run the agent's readiness and drift checks now; the detailed result stays at the hospital."""
        from backend.services import clinical_service
        from backend.services.consortium_service import consortium

        state = consortium.hospital_state(site_id)
        active = clinical_service.registry().active("progression")
        try:
            records = load_site_records(site_id, settings.DATA_DIR)
        except Exception as exc:  # unreadable or outdated local files: training must not start
            readiness = {"status": "blocked", "issues": ["unreadable"], "record_count": None, "labelled": None,
                         "checks": [{"check": "unreadable", "passed": False, "blocking": True, "detail": str(exc)}],
                         "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
            drift = {"status": "unknown", "signals": [], "checked_at": readiness["checked_at"]}
        else:
            model_features = None
            if active:
                try:
                    model_features = clinical_service.load_model(active).preprocessor.features
                except Exception:  # an artefact that does not load is the health check's concern, not readiness
                    model_features = None
            readiness = site_agent.check_readiness(records, state["record_baseline"], model_features, POLICY)
            predictions, feedback = _node_signals() if site_id == settings.NODE_SITE_ID else (None, None)
            drift = site_agent.check_drift(site_agent.local_profile(records), _read(site_id, "baseline.json"),
                                           POLICY, predictions, feedback)
        result = {"site_id": site_id, "readiness": readiness, "drift": drift}
        _write(site_id, "status.json", result)
        return result

    def local_status(self, site_id: str) -> Optional[dict]:
        return _read(site_id, "status.json")

    def save_baseline(self, site_id: str, records) -> None:
        _write(site_id, "baseline.json", site_agent.local_profile(records))

    def run(self, site_id: str) -> dict:
        """One agent cycle: check, then report the heartbeat to the federation (in-process transport)."""
        from backend.services import clinical_service
        from backend.services.consortium_service import consortium
        from backend.services.federation_service import federation

        result = self.check(site_id)
        state = consortium.hospital_state(site_id)
        reg = clinical_service.registry()
        payload = site_agent.heartbeat(
            site_id, result["readiness"], result["drift"],
            {task: (reg.active(task) or {}).get("version_id") for task in ("unified", "progression", "staging")},
            state["last_training"], state["last_successful_training"], state["automation_enabled"],
        )
        return federation.receive_heartbeat(site_id, payload, via="in-process")

    def run_all(self) -> Dict[str, dict]:
        from backend.services.consortium_service import consortium

        results, errors = {}, []
        for site in consortium.members():  # one hospital's failure does not silence the others
            try:
                results[site.site_id] = self.run(site.site_id)
            except Exception as exc:
                errors.append(f"{site.site_id}: {exc}")
        if errors:
            raise RuntimeError("; ".join(errors))
        return results

    def refresh(self) -> None:
        """Report now (after training or a model change) instead of waiting for the next cycle.
        A failure here never undoes the change that triggered it; the next cycle reports again."""
        try:
            self.run_all()
        except Exception as exc:
            audit.record("system", "agent_cycle_failed", None, role="SITE_AGENT", error=str(exc))

    def start(self) -> None:
        if settings.AGENT_INTERVAL_S <= 0 or self._started:
            return
        self._started = True

        def loop() -> None:
            while True:
                try:
                    self.run_all()
                except Exception as exc:  # never let the agent thread die; the next cycle tries again
                    audit.record("system", "agent_cycle_failed", None, role="SITE_AGENT", error=str(exc))
                time.sleep(settings.AGENT_INTERVAL_S)

        threading.Thread(target=loop, daemon=True, name="site-agents").start()


agents = SiteAgentService()
