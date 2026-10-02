"""Federated training runs and the participating sites, as seen by the node's administrator.

This node also hosts the aggregation server, and the other hospitals are
simulated in the same process (see ml/federated/federation.py). A run is
started manually from the interface; the PRD's scheduled loop (FR-24) is not
automated.
"""

import json
import os
import threading
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Dict, List, Optional

from backend.app.core import audit
from backend.app.core.config import settings
from backend.app.services import clinical_service
from ml.data.cohort import MODEL_FEATURES, SITES, load_site_records
from ml.federated.egress import EgressViolation
from ml.federated.federation import FederationConfig, run_federation


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ConsortiumService:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._live: Dict[str, dict] = {}
        self._stop_flags: Dict[str, bool] = {}

    @property
    def runs_dir(self) -> str:
        return os.path.join(settings.DATA_DIR, "runs")

    # --- sites ----------------------------------------------------------------------------
    def sites(self) -> List[dict]:
        last = {}
        for run in self.list_runs():
            for site_id in run["config"]["site_ids"]:
                if run["status"] == "completed" and site_id not in last:
                    last[site_id] = {"run_id": run["run_id"], "at": run.get("finished_at")}
        result = []
        for site in SITES:
            records = load_site_records(site.site_id, settings.DATA_DIR)
            mci = records[records["diagnosis"] == "MCI"]
            real = "adni_site" in records  # built by scripts/build_adni_cohort.py
            scanner = site.scanner
            if real:
                releases = sorted(records["freesurfer"].dropna().astype(str).unique())
                scanner = f"{records['adni_site'].nunique()} ADNI sites; FreeSurfer {', '.join(releases)}"
            result.append({
                "site_id": site.site_id,
                "name": site.name,
                "scanner": scanner,
                "is_this_node": site.site_id == settings.NODE_SITE_ID,
                "connection": "local node" if site.site_id == settings.NODE_SITE_ID else "simulated in-process",
                "records": int(len(records)),
                "mci_with_follow_up": int(mci["converted_24m"].notna().sum()),
                "missing_value_rate": round(float(records[MODEL_FEATURES].isna().mean().mean()), 3),
                "dataset": "ADNI baseline cohort" if real else "synthetic cohort",
                "last_participation": last.get(site.site_id),
            })
        return result

    # --- runs -----------------------------------------------------------------------------
    def start(self, cfg: FederationConfig, user: dict) -> dict:
        cfg.validate()
        with self._lock:
            if any(r["status"] == "running" for r in self._live.values()):
                raise ValueError("A training run is already in progress on this node")
            run_id = f"run-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
            suffix = 1
            while run_id in self._live or os.path.exists(os.path.join(self.runs_dir, f"{run_id}.json")):
                suffix += 1
                run_id = f"{run_id.split('_')[0]}_{suffix}"
            run = {
                "run_id": run_id,
                "status": "running",
                "config": asdict(cfg),
                "started_by": user["username"],
                "started_at": _now(),
                "finished_at": None,
                "current_round": 0,
                "rounds": [],
                "error": None,
            }
            self._live[run_id] = run
            self._stop_flags[run_id] = False
        audit.record(user["username"], "training_started", run_id, task=cfg.task, algorithm=cfg.algorithm,
                     sites=cfg.site_ids, dp=cfg.dp_enabled)
        threading.Thread(target=self._execute, args=(run_id, cfg, user), daemon=True).start()
        return run

    def _execute(self, run_id: str, cfg: FederationConfig, user: dict) -> None:
        run = self._live[run_id]

        def on_round(info: dict) -> None:
            with self._lock:
                run["rounds"].append(info)
                run["current_round"] = info["round"]

        try:
            records = {site_id: load_site_records(site_id, settings.DATA_DIR) for site_id in cfg.site_ids}
            outcome = run_federation(
                cfg, records, registry=clinical_service.registry(), on_round=on_round,
                should_stop=lambda: self._stop_flags.get(run_id, False),
            )
            report = outcome.report
            with self._lock:
                run.update({k: v for k, v in report.items() if k != "rounds"})
                run["status"] = report["status"]
            action = "training_completed" if report["status"] == "completed" else "training_cancelled"
            audit.record("system", action, run_id, model_version=report.get("model_version"),
                         gate_passed=report.get("gate", {}).get("passed"))
        except EgressViolation as exc:
            with self._lock:
                run.update(status="failed", error=f"Blocked by the egress guard: {exc}")
            audit.record("system", "egress_blocked", run_id, reason=str(exc))
        except Exception as exc:  # the run is reported as failed; the node keeps serving
            with self._lock:
                run.update(status="failed", error=str(exc))
            audit.record("system", "training_failed", run_id, error=str(exc))
        finally:
            with self._lock:
                run["finished_at"] = _now()
            self._save(run)

    def stop(self, run_id: str, user: dict) -> dict:
        with self._lock:
            if run_id not in self._live or self._live[run_id]["status"] != "running":
                raise ValueError("That run is not in progress")
            self._stop_flags[run_id] = True
        audit.record(user["username"], "training_stop_requested", run_id)
        return self._live[run_id]

    def _save(self, run: dict) -> None:
        os.makedirs(self.runs_dir, exist_ok=True)
        with open(os.path.join(self.runs_dir, f"{run['run_id']}.json"), "w", encoding="utf-8") as f:
            json.dump(run, f, indent=2)

    def get_run(self, run_id: str) -> Optional[dict]:
        with self._lock:
            if run_id in self._live:
                return json.loads(json.dumps(self._live[run_id]))
        path = os.path.join(self.runs_dir, f"{run_id}.json")
        if not os.path.exists(path) or os.path.basename(path) != f"{run_id}.json":
            return None
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    def list_runs(self) -> List[dict]:
        runs = {}
        if os.path.isdir(self.runs_dir):
            for name in os.listdir(self.runs_dir):
                if name.endswith(".json"):
                    with open(os.path.join(self.runs_dir, name), encoding="utf-8") as f:
                        run = json.load(f)
                    runs[run["run_id"]] = run
        with self._lock:
            for run_id, run in self._live.items():
                runs[run_id] = json.loads(json.dumps(run))
        return sorted(runs.values(), key=lambda r: r["started_at"], reverse=True)


consortium = ConsortiumService()
