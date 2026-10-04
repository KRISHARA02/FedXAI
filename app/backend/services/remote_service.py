"""Remote training cycles (see ml/federated/remote.py): the hub side, stored under data/remote_cycles/.

A cycle is created on the active model, its package is sent to the sites as a file, their update
files are uploaded back here, and running the cycle registers the next model version.
"""

import json
import os
import threading
from datetime import datetime, timezone
from typing import BinaryIO, List

from backend.core import audit
from backend.core.config import settings
from backend.services import clinical_service
from ml.data.cohort import load_site_records
from ml.federated.federation import FederationConfig, SiteNode
from ml.federated.remote import TRAINING_KEYS, check_update, combine, make_package, to_json

MAX_UPDATE_BYTES = 5 * 1024 * 1024
_lock = threading.Lock()


def _dir() -> str:
    return os.path.join(settings.DATA_DIR, "remote_cycles")


def _path(cycle_id: str) -> str:
    return os.path.join(_dir(), f"{cycle_id}.json")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _save(cycle: dict) -> dict:
    os.makedirs(_dir(), exist_ok=True)
    with open(_path(cycle["cycle_id"]), "w", encoding="utf-8") as f:
        json.dump(cycle, f, indent=2)
    return cycle


def get_cycle(cycle_id: str) -> dict:
    if not os.path.exists(_path(cycle_id)):
        raise LookupError(f"Training cycle {cycle_id} not found")
    with open(_path(cycle_id), encoding="utf-8") as f:
        return json.load(f)


def list_cycles() -> List[dict]:
    if not os.path.isdir(_dir()):
        return []
    names = sorted((n for n in os.listdir(_dir()) if n.endswith(".json")), reverse=True)
    return [get_cycle(n[:-5]) for n in names]


def create_cycle(user: dict) -> dict:
    active = clinical_service.registry().active("progression")
    if active is None:
        raise ValueError("Activate a progression model first: a cycle starts from the active model.")
    cfg = FederationConfig()
    cycle = {
        "cycle_id": f"cycle-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}",
        "created_at": _now(), "created_by": user["username"], "base_version": active["version_id"],
        "status": "collecting", "training": {k: getattr(cfg, k) for k in TRAINING_KEYS},
        "updates": {}, "result": None,
    }
    with _lock:
        _save(cycle)
    audit.record(user["username"], "remote_cycle_created", cycle["cycle_id"], base_version=cycle["base_version"])
    return cycle


def package(cycle_id: str, user: dict) -> dict:
    cycle = get_cycle(cycle_id)
    reg = clinical_service.registry()
    entry = reg.get(cycle["base_version"])
    cfg = FederationConfig(**cycle["training"])
    audit.record(user["username"], "remote_package_downloaded", cycle_id, base_version=cycle["base_version"])
    return make_package(cycle_id, entry, reg.verify(entry), cfg)


def add_update(cycle_id: str, stream: BinaryIO, user: dict) -> dict:
    raw = stream.read(MAX_UPDATE_BYTES + 1)
    if len(raw) > MAX_UPDATE_BYTES:
        raise ValueError("The update file is too large to be a FedXAI site update.")
    try:
        update = json.loads(raw)
    except ValueError as exc:
        raise ValueError("The update file is not valid JSON.") from exc
    with _lock:
        cycle = get_cycle(cycle_id)
        if cycle["status"] != "collecting":
            raise ValueError("This cycle has already been run. Create a new cycle.")
        base = clinical_service.registry().load(cycle["base_version"])
        check_update(update, cycle_id, cycle["base_version"], {k: tuple(p.shape) for k, p in base.model.named_parameters()})
        site_id = update["site_id"]
        folder = os.path.join(_dir(), cycle_id)
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, f"{site_id}.json"), "w", encoding="utf-8") as f:
            f.write(to_json(update))
        metric = "pr_auc"
        p = update["payloads"]
        cycle["updates"][site_id] = {
            "received_at": _now(), "received_by": user["username"], "trained_at": update.get("created_at"),
            "num_samples": p["update"]["num_samples"], "epsilon": p["update"]["metrics"].get("epsilon"),
            "train_loss": p["update"]["metrics"].get("train_loss"),
            "before": p["before"]["metrics"].get(metric), "after": p["after"]["metrics"].get(metric),
            "test_patients": p["after"]["metrics"].get("n"),
        }
        _save(cycle)
    audit.record(user["username"], "remote_update_received", cycle_id, site_id=site_id)
    return cycle


def run_cycle(cycle_id: str, user: dict) -> dict:
    with _lock:
        cycle = get_cycle(cycle_id)
        if cycle["status"] != "collecting":
            raise ValueError("This cycle has already been run.")
        if len(cycle["updates"]) < 2:
            raise ValueError("Upload at least two site updates before running the cycle.")
        updates = []
        for site_id in cycle["updates"]:
            with open(os.path.join(_dir(), cycle_id, f"{site_id}.json"), encoding="utf-8") as f:
                updates.append(json.load(f))
        reg = clinical_service.registry()
        base = reg.load(cycle["base_version"])
        cfg = FederationConfig(algorithm="fedavg", site_ids=list(cycle["updates"]), **cycle["training"])
        hub = SiteNode(settings.NODE_SITE_ID, load_site_records(settings.NODE_SITE_ID, settings.DATA_DIR), cfg.task)
        cycle["result"] = combine(base, updates, hub, cfg, reg)
        cycle.update(status="completed", completed_at=_now(), completed_by=user["username"])
        _save(cycle)
    audit.record(user["username"], "remote_cycle_completed", cycle_id, model_version=cycle["result"]["model_version"],
                 gate_passed=cycle["result"]["gate"]["passed"], sites=list(cycle["updates"]))
    return cycle
