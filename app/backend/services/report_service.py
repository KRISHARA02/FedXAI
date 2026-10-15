"""Role-scoped reports. Every number comes from the node's own records: training runs, the model
registry, Site Agent heartbeats and the audit log. Nothing here contains patient-level data.

    global_report(user)     federation-wide, for the super administrator
    site_report(user)       one hospital, for its administrator
    clinical_report(user)   the models in use, for clinicians
"""

from collections import Counter
from datetime import datetime, timedelta, timezone

from backend.core import audit
from backend.core.config import settings
from backend.services import clinical_service
from backend.services.consortium_service import consortium
from backend.services.federation_service import federation
from backend.services.site_agent_service import agents
from ml.model_registry import TASKS

HEADLINE = {"progression": "pr_auc", "staging": "balanced_accuracy", "unified": "balanced_accuracy"}
SECURITY_ACTIONS = ("egress_blocked", "agent_identity_rejected", "login_failed", "login_locked",
                    "model_activation_rejected", "automatic_rollback_paused")
LIFECYCLE_ACTIONS = ("model_activated", "model_rolled_back", "model_revoked", "model_activation_rejected",
                     "release_gate_passed", "release_gate_failed")


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _since(days: int) -> str:
    return (_now() - timedelta(days=days)).isoformat()


def _run_line(run: dict, site_id: str = None) -> dict:
    cfg = run["config"]
    metric = HEADLINE[cfg["task"]]
    sites = run.get("sites") or {}
    epsilons = [m.get("epsilon") for m in sites.values() if m.get("epsilon") is not None]
    line = {
        "run_id": run["run_id"], "task": cfg["task"], "status": run["status"], "trigger": run.get("trigger", "manual"),
        "started_at": run["started_at"], "finished_at": run.get("finished_at"), "metric": metric,
        "consortium_score": (run.get("consortium") or {}).get(metric),
        "model_version": run.get("model_version"), "model_status": run.get("model_status"),
        "gate_passed": (run.get("gate") or {}).get("passed"), "dp_enabled": cfg.get("dp_enabled"),
        "participation": {s: p["status"] for s, p in (run.get("participation") or {}).items()} or
                         {s: "participating" for s in cfg["site_ids"]},
    }
    if site_id is None:
        line["max_epsilon"] = max(epsilons) if epsilons else None
        line["site_scores"] = {s: m.get(metric) for s, m in sites.items()}
    else:
        own = sites.get(site_id) or {}
        line["participation"] = {site_id: line["participation"].get(site_id, "not requested")}
        line["site_score"] = own.get(metric)
        line["site_epsilon"] = own.get("epsilon")
        line["site_local_only"] = own.get(f"local_only_{metric}")
        line["site_validation"] = next((c["passed"] for c in (run.get("gate") or {}).get("checks", [])
                                        if c["check"].startswith(site_id)), None)
    return line


def _hospital_line(site) -> dict:
    state = consortium.hospital_state(site.site_id)
    agent = federation.agent_status(site.site_id)
    beat = agent["heartbeat"] or {}
    return {"site_id": site.site_id, "name": site.name, "location": site.location,
            "participation": state["participation"], "skip_next_round": bool(state["skip_next_round"]),
            "automation_enabled": state["automation_enabled"], "last_successful_training": state["last_successful_training"],
            "agent_state": agent["state"], "last_heartbeat": agent["last_heartbeat"],
            "data_readiness": beat.get("data_readiness_status", "unknown"), "readiness_issues": beat.get("readiness_issues", []),
            "drift": beat.get("drift_status", "unknown"), "drift_features": beat.get("drift_features", [])}


def _lifecycle(reg) -> dict:
    revoked = reg.revoked_ids()
    stages = Counter()
    for e in reg.list_versions():
        stage = ("REVOKED" if e["version_id"] in revoked else "REJECTED" if e["status"] == "rejected"
                 else "ACTIVE" if e["active"] else "WITHDRAWN" if e.get("withdrawn") else "RELEASED")
        stages[stage] += 1
    return {"by_stage": dict(stages), "active": {t: (reg.active(t) or {}).get("version_id") for t in TASKS},
            "revocations": len(revoked)}


def global_report(user: dict) -> dict:
    reg = clinical_service.registry()
    runs = consortium.list_runs()
    month = _since(30)
    entries = audit.recent(5000)
    recent = [e for e in entries if e["ts"] >= month]
    completed = [r for r in runs if r["status"] == "completed"]
    latest = {task: next((r for r in completed if r["config"]["task"] == task), None) for task in TASKS}
    gates = [r for r in completed if r.get("gate")]
    return {
        "generated_at": _now().isoformat(timespec="seconds"),
        "policy": federation.policy(),
        "hospitals": [_hospital_line(s) for s in consortium.members()],
        "disabled_hospitals": consortium.removed(),
        "training": {"total": len(runs), "last_30_days": sum(r["started_at"] >= month for r in runs),
                     "by_status": dict(Counter(r["status"] for r in runs)),
                     "by_trigger": dict(Counter(r.get("trigger", "manual") for r in runs)),
                     "recent": [_run_line(r) for r in runs[:10]]},
        "performance": {task: _run_line(run) if run else None for task, run in latest.items()},
        "release_gate": {"passed": sum(bool(r["gate"].get("passed")) for r in gates),
                         "failed": sum(not r["gate"].get("passed") for r in gates)},
        "lifecycle": _lifecycle(reg),
        "drift_alerts": [e for e in entries if e["action"] == "drift_detected"][:20],
        "security_events": {"counts_30_days": dict(Counter(e["action"] for e in recent if e["action"] in SECURITY_ACTIONS)),
                            "recent": [e for e in entries if e["action"] in SECURITY_ACTIONS][:20],
                            "payloads_blocked_in_training": sum(sum(v.get("blocked", 0) for v in (r.get("egress") or {}).values())
                                                                for r in runs)},
        "audit_summary": {"counts_30_days": dict(Counter(e["action"] for e in recent).most_common(15)),
                          "chain": audit.verify_chain()},
    }


def site_report(user: dict) -> dict:
    site_id = user["hospital_id"]
    from backend.api.routes.audit_log import hospital_entries  # shared filter for "this hospital's" entries

    site = next((s for s in consortium.members() if s.site_id == site_id), None)
    reg = clinical_service.registry()
    runs = [r for r in consortium.list_runs()
            if site_id in r["config"]["site_ids"] or site_id in (r.get("participation") or {})]
    entries = hospital_entries(site_id, 200)
    versions = []
    for e in reg.list_versions():
        own = e["metrics"].get("sites", {}).get(site_id)
        if own is not None or e["active"]:
            versions.append({"version_id": e["version_id"], "task": e["task"], "active": e["active"], "status": e["status"],
                             "withdrawn": bool(e.get("withdrawn")), "revoked": reg.is_revoked(e["version_id"]),
                             "site_score": (own or {}).get(HEADLINE[e["task"]]), "site_epsilon": (own or {}).get("epsilon"),
                             "metric": HEADLINE[e["task"]], "created_at": e["created_at"]})
    return {
        "generated_at": _now().isoformat(timespec="seconds"),
        "hospital": _hospital_line(site) if site else {"site_id": site_id, "disabled": True},
        "local_checks": agents.local_status(site_id),
        "training": [_run_line(r, site_id) for r in runs[:15]],
        "deployment": {"active": {t: (reg.active(t) or {}).get("version_id") for t in TASKS}, "versions": versions[:20]},
        "agent_activity": [e for e in entries if e["actor"] == f"agent-{site_id}"][:20],
        "audit": entries[:30],
    }


LIMITATIONS = [  # shown to clinicians: plain clinical language, no model or software terms
    "Research prototype: the estimate supports, and does not replace, clinical judgement.",
    "Learned from research participants (ADNI) or synthetic records; how well it works in routine clinical practice is not yet established.",
    "The 12- and 24-month risk is meant for patients who are not demented yet; it is not shown when Alzheimer's dementia is the most likely stage.",
    "The explanation shows which findings moved this patient's estimate; it does not show what caused the disease.",
    "If too many results are missing, the tool gives no estimate rather than a guess.",
]


def clinical_report(user: dict) -> dict:
    reg = clinical_service.registry()
    models = []
    for task in TASKS:
        entry = reg.active(task)
        if entry is None:
            models.append({"task": task, "title": TASKS[task]["title"], "active": None})
            continue
        consortium_metrics = entry["metrics"].get("consortium", {})
        keep = ("pr_auc", "roc_auc", "recall_at_threshold", "specificity_at_threshold", "recall_at_spec70",
                "balanced_accuracy", "macro_f1", "n", "positives")
        models.append({"task": task, "title": TASKS[task]["title"], "active": {
            "version_id": entry["version_id"], "created_at": entry["created_at"], "activated_at": entry["activated_at"],
            "hospitals": len(entry["metrics"].get("sites", {})), "metrics": {k: consortium_metrics.get(k) for k in keep},
            "restored_from": entry.get("restored_from"), "differential_privacy": bool(entry["training"].get("dp_enabled")),
        }})
    return {"generated_at": _now().isoformat(timespec="seconds"), "node": settings.NODE_SITE_ID, "models": models,
            "limitations": LIMITATIONS,
            "explanations": "For each assessment the tool shows which findings raised or lowered this patient's estimate, "
                            "and by how many percentage points, compared with an average patient. Together they add up to "
                            "the difference between this patient's estimate and the average. If this explanation cannot be "
                            "produced, no estimate is shown."}
