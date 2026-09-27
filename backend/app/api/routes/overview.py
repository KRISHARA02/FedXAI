"""Dashboard summary for the signed-in user. Every number comes from the node's own data."""

from fastapi import APIRouter, Depends

from backend.app.core import audit
from backend.app.core.config import settings
from backend.app.core.database import get_connection
from backend.app.core.sessions import current_user
from backend.app.services import clinical_service
from backend.app.services.consortium_service import consortium
from ml.data.cohort import SITE_BY_ID, SITES

router = APIRouter()


@router.get("/overview")
def overview(user: dict = Depends(current_user)):
    reg = clinical_service.registry()
    with get_connection() as conn:
        patients = conn.execute("SELECT COUNT(*) FROM patients").fetchone()[0]
        assessments = conn.execute("SELECT COUNT(*) FROM assessments").fetchone()[0]
    runs = consortium.list_runs()
    latest = runs[0] if runs else None
    activity = [e for e in audit.recent(40) if e["action"] not in ("patient_viewed",)][:8]
    return {
        "node": {"site_id": settings.NODE_SITE_ID, "name": SITE_BY_ID[settings.NODE_SITE_ID].name},
        "sites": len(SITES),
        "active_models": {task: reg.active(task) for task in ("progression", "staging")},
        "pending_versions": [e["version_id"] for e in reg.list_versions() if e["status"] == "released" and not e["active"]],
        "latest_run": None if latest is None else {
            k: latest.get(k) for k in ("run_id", "status", "current_round", "started_at", "finished_at", "consortium", "model_version", "model_status")
        } | {"rounds_total": latest["config"]["rounds"], "algorithm": latest["config"]["algorithm"], "task": latest["config"]["task"],
             "sites": latest["config"]["site_ids"]},
        "patients": patients,
        "assessments": assessments,
        "feedback": clinical_service.feedback_summary(),
        "recent_activity": activity,
    }
