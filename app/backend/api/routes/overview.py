"""Dashboard summary for the signed-in user. Every number comes from the node's own data."""

from fastapi import APIRouter, Depends

from backend.core import audit
from backend.core.config import settings
from backend.core.database import get_connection
from backend.core.permissions import has
from backend.core.sessions import current_user, session_activity
from backend.services import clinical_service
from backend.services.consortium_service import consortium
from ml.data.cohort import SITE_BY_ID

router = APIRouter()


def _run_summary(run: dict) -> dict:
    """One line per run: what was trained, where, and what it produced."""
    cfg = run["config"]
    metric = "pr_auc" if cfg["task"] == "progression" else "balanced_accuracy"
    return {
        "run_id": run["run_id"], "status": run["status"], "task": cfg["task"], "algorithm": cfg["algorithm"],
        "trigger": run.get("trigger", "manual"), "current_round": run["current_round"], "rounds_total": cfg["rounds"],
        "started_at": run["started_at"], "finished_at": run.get("finished_at"),
        "sites": [{"site_id": s, "name": SITE_BY_ID[s].name, "location": SITE_BY_ID[s].location} for s in cfg["site_ids"]],
        "metric": metric, "score": (run.get("consortium") or {}).get(metric),
        "model_version": run.get("model_version"), "model_status": run.get("model_status"),
        "auto_activated": run.get("auto_activated", False),
    }


def _hospitals(runs: list, sessions: list) -> list:
    """Per member hospital: when it last trained, how often, how well, and (this node) time signed in."""
    completed = [r for r in runs if r["status"] == "completed"]
    result = []
    for site in consortium.members():
        mine = [r for r in completed if site.site_id in r["config"]["site_ids"]]
        last = mine[0] if mine else None
        metric = "pr_auc" if last and last["config"]["task"] == "progression" else "balanced_accuracy"
        is_node = site.site_id == settings.NODE_SITE_ID
        result.append({
            "site_id": site.site_id, "name": site.name, "location": site.location, "is_this_node": is_node,
            "cycles": len(mine), "last_trained_at": last.get("finished_at") if last else None,
            "last_run": last["run_id"] if last else None, "task": last["config"]["task"] if last else None,
            "metric": metric, "score": ((last.get("sites") or {}).get(site.site_id) or {}).get(metric) if last else None,
            # Users sign in at their own hospital's node; only this node's sign-ins are visible here.
            "signed_in_now": sum(s["state"] == "online" for s in sessions) if is_node else None,
            "time_signed_in_s": sum(s["duration_s"] for s in sessions) if is_node else None,
        })
    return result


AUTOMATIC_ACTORS = ("system", "scheduler")
CLINICAL_ACTIONS = ("patient_created", "visit_created", "visit_updated", "assessment_created", "assessment_feedback",
                    "report_exported", "scans_uploaded", "scans_measured")


def _with_actions(sessions: list, events: list) -> list:
    """Each sign-in with what that user did during it (sign-in and sign-out are the session itself)."""
    from datetime import datetime, timezone

    now = datetime.now(timezone.utc)
    when = lambda ts: datetime.fromisoformat(ts)
    spans = []
    for s in sessions:
        s["actions"] = []
        start = when(s["signed_in_at"]).replace(microsecond=0)  # audit times are whole seconds
        end = when(s["signed_out_at"]) if s["signed_out_at"] else (now if s["state"] == "online" else when(s["last_active_at"]))
        spans.append((start, end, s))
    for e in events:  # newest first, as audit.recent returns them
        if e["action"] in ("login", "logout"):
            continue
        ts = when(e["ts"])
        # ponytail: the audit log has no session id; with overlapping sign-ins the latest open one gets the action
        open_ = [(start, s) for start, end, s in spans if s["username"] == e["actor"] and start <= ts <= end]
        if open_:
            max(open_, key=lambda o: o[0])[1]["actions"].append({"ts": e["ts"], "action": e["action"], "target": e["target"]})
    return sessions


def _scoped(entry, admin: bool):
    """Other hospitals' local results are federation information: only the federation view keeps them."""
    if entry is None or admin:
        return entry
    return {**entry, "metrics": {**entry["metrics"], "sites": {}}}


@router.get("/overview")
def overview(user: dict = Depends(current_user)):
    reg = clinical_service.registry()
    with get_connection() as conn:
        patients = conn.execute("SELECT COUNT(*) FROM patients").fetchone()[0]
        assessments = conn.execute("SELECT COUNT(*) FROM assessments").fetchone()[0]
    runs = consortium.list_runs()
    latest = runs[0] if runs else None
    admin = has(user, "federation:view")
    # Patient-level items (names, codes, per-patient activity) are for this hospital's clinicians only.
    clinical = has(user, "patient:view_self") and user.get("hospital_id") == settings.NODE_SITE_ID
    sessions = _with_actions(session_activity(), audit.recent(1000)) if admin else []
    # Clinical work only; administrators see sign-ins and training in their own tables.
    activity = [e for e in audit.recent(500) if e["action"] in CLINICAL_ACTIONS][:8]
    return {
        "node": {"site_id": settings.NODE_SITE_ID, "name": SITE_BY_ID[settings.NODE_SITE_ID].name},
        "sites": len(consortium.members()),
        "active_models": {task: _scoped(reg.active(task), admin) for task in ("unified", "progression", "staging")},
        "pending_versions": [e["version_id"] for e in reg.list_versions() if e["status"] == "released" and not e["active"]],
        "latest_run": None if latest is None else {
            k: latest.get(k) for k in ("run_id", "status", "current_round", "started_at", "finished_at", "consortium", "model_version", "model_status")
        } | {"rounds_total": latest["config"]["rounds"], "algorithm": latest["config"]["algorithm"], "task": latest["config"]["task"],
             "sites": latest["config"]["site_ids"]},
        "schedule": consortium.schedule(),
        "recent_runs": [_run_summary(r) for r in runs[:8]],
        "patients": patients,
        "assessments": assessments,
        "assessment_counts": clinical_service.assessment_counts(),
        "recent_assessments": clinical_service.list_assessments(limit=5) if clinical else [],
        "feedback": clinical_service.feedback_summary(),
        "recent_activity": activity if clinical else [],
    } | ({"sessions": sessions, "hospitals": _hospitals(runs, sessions),
          "automatic_activity": [e for e in audit.recent(200) if e["actor"] in AUTOMATIC_ACTORS][:6]} if admin else {})
