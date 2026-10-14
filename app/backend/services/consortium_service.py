"""Federated training runs and the participating sites, as seen by the node's administrator.

This node also hosts the aggregation server, and the other hospitals are
simulated in the same process (see app/ml/federated/federation.py). A run is
started manually from the interface, or by the monthly scheduler (FR-24): each task
is retrained on the 30th of the month (last day in February) after its last run, with the same
settings, and the new
version is activated if it passes the release gate.
"""

import calendar
import json
import string
import os
import threading
from dataclasses import asdict
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional

from backend.core import audit
from backend.core.config import settings
from backend.services import clinical_service
from ml.data.cohort import MODEL_FEATURES, SITE_BY_ID, SITES, SiteProfile, load_site_records
from ml.federated.egress import EgressViolation
from ml.federated.federation import FederationConfig, run_federation
from ml.model_registry import RegistryError


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def next_cycle(after: datetime) -> datetime:
    """The first 30th of a month (the month's last day if shorter) strictly after `after`."""
    year, month = after.year, after.month
    while True:
        day = min(30, calendar.monthrange(year, month)[1])
        candidate = datetime(year, month, day, tzinfo=timezone.utc)
        if candidate > after:
            return candidate
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)


def is_major_cycle(cycle: Optional[str]) -> bool:
    """The December cycle closes the year: its model is the next major version (1.11 -> 2.0)."""
    return cycle is not None and datetime.fromisoformat(cycle).month == 12


BUILTIN_SITES = list(SITES)


def _new_profile(entry: dict) -> SiteProfile:
    """A hospital added from the interface. Synthetic cohort with neutral scanner bias (prototype)."""
    return SiteProfile(
        site_id=entry["site_id"], name=entry["name"], location=entry.get("location", ""),
        scanner="not recorded", num_subjects=entry["num_patients"], diagnosis_mix=(0.30, 0.50, 0.20),
        education_mean=13.0,
        volume_bias={"hippocampus": 1.0, "entorhinal": 1.0, "ventricles": 1.0, "whole_brain": 1.0},
        missing_rates={"moca": 0.30, "ravlt": 0.20, "csf": 0.60, "plasma": 0.85, "mri": 0.10},
    )


SCHEDULED_TASKS = ("unified",)

class ConsortiumService:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._live: Dict[str, dict] = {}
        self._stop_flags: Dict[str, bool] = {}
        self._threads: Dict[str, threading.Thread] = {}

    @property
    def runs_dir(self) -> str:
        return os.path.join(settings.DATA_DIR, "runs")

    # --- hospital membership ----------------------------------------------------------------
    @property
    def _hospitals_path(self) -> str:
        return os.path.join(settings.DATA_DIR, "hospitals.json")

    def _registry(self) -> dict:
        """Hospitals added or removed by the administrator. Created on first use; its date anchors
        the first monthly cycle."""
        path = self._hospitals_path
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                reg = json.load(f)
        else:
            reg = {"created_at": _now(), "added": [], "removed": []}
            self._write_registry(reg)
        reg.setdefault("state", {})
        for entry in reg["added"]:  # make added hospitals known to the cohort loader
            SITE_BY_ID.setdefault(entry["site_id"], _new_profile(entry))
        return reg

    def _write_registry(self, reg: dict) -> None:
        os.makedirs(settings.DATA_DIR, exist_ok=True)
        with open(self._hospitals_path, "w", encoding="utf-8") as f:
            json.dump(reg, f, indent=2)

    def members(self) -> List[SiteProfile]:
        """Hospitals that currently take part in the monthly cycle."""
        reg = self._registry()
        sites = BUILTIN_SITES + [SITE_BY_ID[e["site_id"]] for e in reg["added"]]
        return [s for s in sites if s.site_id not in reg["removed"]]

    def removed(self) -> List[dict]:
        reg = self._registry()
        return [{"site_id": s, "name": SITE_BY_ID[s].name, "location": SITE_BY_ID[s].location} for s in reg["removed"]]

    def add_hospital(self, name: str, location: str, num_patients: int, user: dict) -> dict:
        with self._lock:
            reg = self._registry()
            taken = set(SITE_BY_ID) | {e["site_id"] for e in reg["added"]}
            letter = next((c for c in string.ascii_lowercase if f"hospital_{c}" not in taken), None)
            if letter is None:
                raise ValueError("No more hospitals can be added to this prototype")
            entry = {"site_id": f"hospital_{letter}", "name": name, "location": location, "num_patients": num_patients}
            reg["added"].append(entry)
            self._write_registry(reg)
            self._registry()
        audit.record(user["username"], "hospital_added", entry["site_id"], role=user["role"], hospital_id=entry["site_id"], name=name, location=location)
        return entry

    def remove_hospital(self, site_id: str, user: dict) -> None:
        with self._lock:
            reg = self._registry()
            member_ids = [s.site_id for s in self.members()]
            if site_id not in member_ids:
                raise LookupError(f"Hospital {site_id} is not part of the consortium")
            if site_id == settings.NODE_SITE_ID:
                raise ValueError("This node's own hospital cannot be removed")
            if len(member_ids) <= 2:
                raise ValueError("Federated training needs at least two hospitals")
            reg["removed"].append(site_id)
            self._write_registry(reg)
        audit.record(user["username"], "hospital_disabled", site_id, role=user["role"], hospital_id=site_id)

    def restore_hospital(self, site_id: str, user: dict) -> None:
        with self._lock:
            reg = self._registry()
            if site_id not in reg["removed"]:
                raise LookupError(f"Hospital {site_id} was not removed")
            reg["removed"].remove(site_id)
            self._write_registry(reg)
        audit.record(user["username"], "hospital_restored", site_id, role=user["role"], hospital_id=site_id)

    # --- hospital operational state (one record per hospital, kept with the membership) --------
    # participation: ACTIVE (takes part in rounds) or PAUSED (left out until resumed);
    # skip_next_round: left out of the next round only; automation_enabled: the Site Agent may act on its
    # own (join scheduled rounds, roll back a model that fails to load); record_baseline: the record count
    # at the hospital's last successful training, which the readiness check compares against.
    # region_id is reserved for a future Federation -> Region -> Hospital level and is not used yet.
    STATE_DEFAULTS = {"participation": "ACTIVE", "skip_next_round": None, "automation_enabled": True,
                      "record_baseline": None, "last_training": None, "last_successful_training": None,
                      "region_id": None, "updated_at": None, "updated_by": None}

    def hospital_state(self, site_id: str) -> dict:
        return {**self.STATE_DEFAULTS, **self._registry()["state"].get(site_id, {})}

    def _update_state(self, site_id: str, user: Optional[dict] = None, **changes) -> dict:
        with self._lock:
            reg = self._registry()
            state = {**self.STATE_DEFAULTS, **reg["state"].get(site_id, {}), **changes, "updated_at": _now()}
            if user is not None:
                state["updated_by"] = user["username"]
            reg["state"][site_id] = state
            self._write_registry(reg)
        return state

    def _member(self, site_id: str) -> SiteProfile:
        site = next((s for s in self.members() if s.site_id == site_id), None)
        if site is None:
            raise LookupError(f"Hospital {site_id} is not an active member of the federation")
        return site

    def set_participation(self, site_id: str, action: str, reason: str, user: dict) -> dict:
        """Hospital administrator: participate / skip the next round / pause / resume."""
        self._member(site_id)
        if action == "skip":
            state = self._update_state(site_id, user, skip_next_round={"reason": reason, "at": _now(), "by": user["username"]})
        elif action == "pause":
            state = self._update_state(site_id, user, participation="PAUSED")
        elif action in ("participate", "resume"):
            state = self._update_state(site_id, user, participation="ACTIVE", skip_next_round=None)
        else:
            raise ValueError(f"Unknown participation action {action!r}")
        audit.record(user["username"], f"training_participation_{action}", site_id, role=user["role"],
                     hospital_id=site_id, reason=reason or None, participation=state["participation"])
        return state

    def set_automation(self, site_id: str, enabled: bool, reason: str, user: dict) -> dict:
        self._member(site_id)
        state = self._update_state(site_id, user, automation_enabled=enabled)
        audit.record(user["username"], "automation_resumed" if enabled else "automation_paused", site_id,
                     role=user["role"], hospital_id=site_id, reason=reason or None)
        return state

    def acknowledge_records(self, site_id: str, count: int, user: dict) -> dict:
        """The administrator confirms an unexpected change in record count is genuine (new baseline)."""
        self._member(site_id)
        previous = self.hospital_state(site_id)["record_baseline"]
        state = self._update_state(site_id, user, record_baseline=count)
        audit.record(user["username"], "readiness_record_count_confirmed", site_id, role=user["role"],
                     hospital_id=site_id, previous=previous, confirmed=count)
        return state

    def plan_participation(self, site_ids: List[str], trigger: str) -> Dict[str, dict]:
        """Which requested hospitals take part in this round, and why the others do not.

        Never assumes every hospital is available: a paused hospital, one skipping this round, one whose
        automation is paused (scheduled rounds only) and one whose Site Agent blocks training on data
        readiness are left out. Being left out is recorded, not treated as a failure.
        """
        from backend.services.site_agent_service import agents  # the agent service imports this module

        plan = {}
        for site_id in site_ids:
            state = self.hospital_state(site_id)
            if state["participation"] == "PAUSED":
                plan[site_id] = {"status": "paused", "reason": "Hospital paused its participation"}
            elif state["skip_next_round"]:
                plan[site_id] = {"status": "skipped", "reason": state["skip_next_round"].get("reason") or "Hospital opted out of this training round"}
            elif trigger == "scheduled" and not state["automation_enabled"]:
                plan[site_id] = {"status": "automation_paused", "reason": "Site Agent automation is paused; scheduled rounds need it"}
            else:
                readiness = agents.check(site_id)["readiness"]
                if readiness["status"] == "blocked":
                    plan[site_id] = {"status": "blocked", "reason": "Training blocked due to data readiness validation: " +
                                     ", ".join(readiness["issues"])}
                else:
                    plan[site_id] = {"status": "participating", "reason": None}
        return plan

    # --- sites ----------------------------------------------------------------------------
    def sites(self) -> List[dict]:
        last = {}
        for run in self.list_runs():
            for site_id in run["config"]["site_ids"]:
                if run["status"] == "completed" and site_id not in last:
                    last[site_id] = {"run_id": run["run_id"], "at": run.get("finished_at")}
        result = []
        for site in self.members():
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
                "location": site.location,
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
    def start(self, cfg: FederationConfig, user: dict, trigger: str = "manual", cycle: Optional[str] = None) -> dict:
        """`cycle` is the monthly cycle date a scheduled run trains for; the December cycle releases a new major version."""
        from backend.services.federation_service import federation

        cfg.validate()
        if any(r["status"] == "running" for r in self._live.values()):
            raise ValueError("A training run is already in progress on this node")
        policy = federation.policy()
        # The policy is a ceiling: a run (or script) that asks for stricter limits keeps them.
        cfg.gate_tolerance = min(cfg.gate_tolerance, policy["gate_tolerance"])
        cfg.max_epsilon = min(cfg.max_epsilon, policy["max_epsilon"])
        plan = self.plan_participation(cfg.site_ids, trigger)
        cfg.site_ids = [s for s in cfg.site_ids if plan[s]["status"] == "participating"]
        if len(cfg.site_ids) < 2:
            raise ValueError("Federated training needs at least two participating hospitals; "
                             f"available: {', '.join(cfg.site_ids) or 'none'}")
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
                "trigger": trigger,
                "cycle": cycle,
                "participation": plan,
                "started_at": _now(),
                "finished_at": None,
                "current_round": 0,
                "rounds": [],
                "error": None,
            }
            self._live[run_id] = run
            self._stop_flags[run_id] = False
        # Recorded only once the run is certain to happen: a refused start leaves no "skipped" trail.
        for site_id, entry in plan.items():
            if entry["status"] != "participating":
                audit.record(user["username"], "training_blocked" if entry["status"] == "blocked" else "training_skipped",
                             site_id, role=user.get("role", "system"), hospital_id=site_id, reason=entry["reason"],
                             participation=entry["status"], run_id=run_id)
        audit.record(user["username"], "training_started", run_id, role=user.get("role", "system"), task=cfg.task,
                     algorithm=cfg.algorithm, sites=cfg.site_ids, dp=cfg.dp_enabled,
                     left_out={s: e["status"] for s, e in plan.items() if e["status"] != "participating"})
        thread = threading.Thread(target=self._execute, args=(run_id, cfg, user), daemon=True)
        self._threads[run_id] = thread
        thread.start()
        return run

    def wait_idle(self, timeout: float = 300) -> None:
        """Block until every run started in this process has finished, including its bookkeeping."""
        deadline = time.time() + timeout
        for thread in list(self._threads.values()):
            thread.join(max(0.0, deadline - time.time()))

    def _left_out_records(self, cfg: FederationConfig) -> tuple:
        """Member hospitals that do not train in this round: their records (for the release gate's
        inference-only check) and the ones that could not be read, with the reason."""
        records, unreadable = {}, {}
        for site in self.members():
            if site.site_id in cfg.site_ids:
                continue
            try:
                records[site.site_id] = load_site_records(site.site_id, settings.DATA_DIR)
            except Exception as exc:
                unreadable[site.site_id] = str(exc)[:200]
        return records, unreadable

    def _execute(self, run_id: str, cfg: FederationConfig, user: dict) -> None:
        run = self._live[run_id]

        def on_round(info: dict) -> None:
            with self._lock:
                run["rounds"].append(info)
                run["current_round"] = info["round"]

        # The run stays "running" until everything below is done and saved, so nothing reads a finished
        # run whose model is not yet activated or whose record is not yet written.
        final_status = "failed"
        try:
            records = {site_id: load_site_records(site_id, settings.DATA_DIR) for site_id in cfg.site_ids}
            left_out, unreadable = self._left_out_records(cfg)
            outcome = run_federation(
                cfg, records, registry=clinical_service.registry(), on_round=on_round,
                should_stop=lambda: self._stop_flags.get(run_id, False),
                major_release=is_major_cycle(run.get("cycle")),
                evaluation_records=left_out, not_evaluated=unreadable,
            )
            report = outcome.report
            with self._lock:
                run.update({k: v for k, v in report.items() if k not in ("rounds", "status")})
            final_status = report["status"]
            action = "training_completed" if report["status"] == "completed" else "training_cancelled"
            audit.record("system", action, run_id, model_version=report.get("model_version"),
                         gate_passed=report.get("gate", {}).get("passed"))
            if report["status"] == "completed":
                try:
                    self._after_training(run, cfg, records)
                except Exception as exc:  # bookkeeping never fails a model that was trained and registered
                    audit.record("system", "post_training_update_failed", run_id, error=str(exc))
            if run.get("trigger") == "scheduled" and report.get("model_status") == "released":
                from backend.services.federation_service import federation
                if federation.policy()["auto_activate_scheduled"]:
                    self._activate_latest(run)
                else:
                    with self._lock:
                        run["auto_activated"] = False
                        run["activation_refused"] = "Automatic activation of scheduled versions is turned off in the federation policy"
        except EgressViolation as exc:
            with self._lock:
                run.update(error=f"Blocked by the egress guard: {exc}")
            final_status = "failed"
            audit.record("system", "egress_blocked", run_id, reason=str(exc))
        except Exception as exc:  # the run is reported as failed; the node keeps serving
            with self._lock:
                run.update(error=str(exc))
            final_status = "failed"
            audit.record("system", "training_failed", run_id, error=str(exc))
        finally:
            with self._lock:
                run["status"] = final_status
                run["finished_at"] = _now()
            self._save(run)

    def _after_training(self, run: dict, cfg: FederationConfig, records: Dict[str, "object"]) -> None:
        """Record the release-gate result, and let each participating hospital's Site Agent keep its new
        baseline (record count and input profile, both kept at the hospital) for readiness and drift."""
        from backend.services.site_agent_service import agents

        gate = run.get("gate") or {}
        audit.record("system", "release_gate_passed" if gate.get("passed") else "release_gate_failed",
                     run.get("model_version"), run_id=run["run_id"],
                     failed=[c["check"] for c in gate.get("checks", []) if not c["passed"]])
        for site_id in cfg.site_ids:
            self._update_state(site_id, last_training=run["started_at"], last_successful_training=_now(),
                               record_baseline=int(len(records[site_id])))
            agents.save_baseline(site_id, records[site_id])
        # "Skip the next round" is used up only by a round that actually ran without the hospital.
        for site_id, entry in run.get("participation", {}).items():
            if entry["status"] == "skipped":
                self._update_state(site_id, skip_next_round=None)
        agents.refresh()

    def _activate_latest(self, run: dict) -> None:
        """A scheduled run that passed the release gate is put forward for activation, through the same
        validated path as an administrator's request (release gate, privacy, revocation, signature and a
        health check before it goes live). A refused version stays released and the current one stays active."""
        from backend.services import lifecycle_service

        if not self.hospital_state(settings.NODE_SITE_ID)["automation_enabled"]:
            reason = f"Automation is paused at {settings.NODE_SITE_ID}; the version stays released until an administrator activates it"
            audit.record("scheduler", "model_activation_rejected", run["model_version"], role="system",
                         hospital_id=settings.NODE_SITE_ID, result="rejected", reason=reason)
            with self._lock:
                run["auto_activated"] = False
                run["activation_refused"] = reason
            return
        try:
            lifecycle_service.activate(run["model_version"], {"username": "scheduler", "role": "system"})
        except lifecycle_service.LifecycleError as exc:
            with self._lock:
                run["auto_activated"] = False
                run["activation_refused"] = str(exc)
            return
        with self._lock:
            run["auto_activated"] = True

    # --- monthly schedule -----------------------------------------------------------------
    def schedule(self) -> List[dict]:
        """Per task: when it was last trained and when the next scheduled run is due. The monthly cycle trains
        the unified network, which replaced the separate progression and staging models."""
        result = []
        for task in SCHEDULED_TASKS:
            last = next((r for r in self.list_runs() if r["config"]["task"] == task and r["status"] == "completed"), None)
            next_due = None
            if settings.RETRAIN_DAYS > 0:
                since = last["started_at"] if last else self._registry()["created_at"]
                next_due = next_cycle(datetime.fromisoformat(since)).isoformat(timespec="seconds")
            result.append({"task": task, "last_run": last["run_id"] if last else None,
                           "last_trained_at": last["started_at"] if last else None, "next_due_at": next_due,
                           "interval_days": settings.RETRAIN_DAYS})
        return result

    def run_due(self) -> Optional[dict]:
        """Start one overdue task on the current member hospitals, reusing its last run's settings
        (the defaults for a task never trained)."""
        now = datetime.now(timezone.utc)
        for item in self.schedule():
            if item["next_due_at"] and datetime.fromisoformat(item["next_due_at"]) <= now:
                last = self.get_run(item["last_run"]) if item["last_run"] else {"config": {"task": item["task"]}}
                fields = FederationConfig.__dataclass_fields__
                cfg = FederationConfig.for_task(item["task"], **{k: v for k, v in last["config"].items()
                                                                 if k in fields and k != "task"})
                cfg.site_ids = [s.site_id for s in self.members()]
                try:
                    return self.start(cfg, {"username": "scheduler"}, trigger="scheduled", cycle=item["next_due_at"])
                except ValueError:  # another run is in progress; try again on the next check
                    return None
        return None

    def start_scheduler(self, check_every_s: int = 3600) -> None:
        if settings.RETRAIN_DAYS <= 0 or getattr(self, "_scheduler_started", False):
            return
        self._scheduler_started = True

        def loop() -> None:
            while True:
                try:
                    self.run_due()
                except Exception as exc:  # never let the scheduler thread die
                    audit.record("system", "training_failed", None, error=f"scheduler: {exc}")
                time.sleep(check_every_s)

        threading.Thread(target=loop, daemon=True, name="retrain-scheduler").start()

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
