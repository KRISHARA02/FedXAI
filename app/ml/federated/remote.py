"""Remote training cycle: real hospitals (or team members) train the general model on their own data.

One cycle, exchanged as files instead of over the in-process simulation:

    1. Package   the hub exports the active model (weights, frozen preprocessing, calibration,
                 threshold) plus the training settings, with the SHA-256 of the model artefact
    2. Site      each site runs scripts/site_train.py on its own CSV: it scores the model it was
                 sent on its held-out patients, trains one local round (DP-SGD by default), scores
                 its local copy, and writes an update file. Every part of that file passes the
                 same egress guard as the simulation (weights, sample count, metrics only)
    3. Cycle     the hub re-checks every update against the allow-list, averages the weight
                 updates (FedAvg, weighted by patients), scores the result on its own held-out
                 patients, applies the release gate and registers the next version

The preprocessing, calibration and decision threshold stay those of the base model: refitting
them needs another exchange of sums with every site.
"""

import copy
import hashlib
import json
from datetime import datetime, timezone
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from ml.data.cohort import FEATURE_BY_NAME, FEATURES
from ml.federated.egress import SITE_ID_PATTERN, EgressViolation, check_payload
from ml.federated.federation import HEADLINE_METRIC, FederationConfig, SiteNode, aggregate
from ml.model_registry import LoadedModel

PACKAGE_FORMAT = "fedxai-model-package/1"
UPDATE_FORMAT = "fedxai-site-update/1"
REQUIRED_COLUMNS = [f.name for f in FEATURES] + ["diagnosis", "converted_24m"]
MIN_LABELLED, MIN_PER_CLASS = 30, 5
TRAINING_KEYS = ("task", "local_epochs", "batch_size", "learning_rate", "dp_enabled", "noise_multiplier", "clip_norm", "delta")


def _artefact_digest(artefact: dict) -> str:
    # The registry hashes exactly these bytes when it writes the artefact file.
    return hashlib.sha256(json.dumps(artefact, sort_keys=True).encode()).hexdigest()


def make_package(cycle_id: str, entry: dict, artefact_bytes: bytes, cfg: FederationConfig) -> dict:
    return {
        "format": PACKAGE_FORMAT,
        "cycle_id": cycle_id,
        "base_version": entry["version_id"],
        "sha256": entry["sha256"],
        "artefact": json.loads(artefact_bytes),
        "training": {k: getattr(cfg, k) for k in TRAINING_KEYS},
    }


def check_site_records(records: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """(problems that stop training, warnings) for a site's CSV, in words a team member can act on."""
    problems, warnings = [], []
    missing = [c for c in REQUIRED_COLUMNS if c not in records.columns]
    if missing:
        problems.append(f"Missing columns: {', '.join(missing)}. Leave a value blank if it was not measured, but keep the column.")
        return problems, warnings
    labelled = records[(records["diagnosis"] == "MCI") & records["converted_24m"].notna()]
    converters = int((labelled["converted_24m"] == 1).sum())
    if len(labelled) < MIN_LABELLED or converters < MIN_PER_CLASS or len(labelled) - converters < MIN_PER_CLASS:
        problems.append(
            f"Need at least {MIN_LABELLED} patients with diagnosis 'MCI' and a 24-month outcome (converted_24m 0 or 1), "
            f"including {MIN_PER_CLASS} who converted and {MIN_PER_CLASS} who did not. Found {len(labelled)} "
            f"({converters} converted)."
        )
    if not set(labelled["converted_24m"].dropna().unique()) <= {0, 1}:
        problems.append("converted_24m must be 0 (stayed MCI) or 1 (progressed to Alzheimer's dementia) or blank.")
    for f in FEATURES:
        values = pd.to_numeric(records[f.name], errors="coerce")
        bad = int(((values < f.low) | (values > f.high)).sum())
        if bad:
            warnings.append(f"{f.label}: {bad} value(s) outside {f.low}-{f.high} {f.unit} (check the unit; brain volumes are in mm³).")
    return problems, warnings


def train_at_site(package: dict, records: pd.DataFrame, site_id: str, seed: int = 42) -> dict:
    """One local round on this site's records. Returns the update file's content (egress-checked)."""
    if package.get("format") != PACKAGE_FORMAT:
        raise ValueError("This is not a FedXAI model package.")
    if _artefact_digest(package["artefact"]) != package["sha256"]:
        raise ValueError("The model package has been changed since it was exported (checksum mismatch). Ask for a new one.")
    if not SITE_ID_PATTERN.match(site_id):
        raise ValueError("Site id must be lowercase letters, digits or _ (for example team_ravi).")
    problems, _ = check_site_records(records)
    if problems:
        raise ValueError("\n".join(problems))

    training = package["training"]
    base = LoadedModel({"version_id": package["base_version"]}, package["artefact"])
    cfg = FederationConfig(algorithm="fedavg", site_ids=[site_id], seed=seed, **training)
    threshold = base.threshold if cfg.task == "progression" else None

    node = SiteNode(site_id, records, cfg.task, seed=seed)
    node.prepare(base.preprocessor)
    before = node.evaluate(base.model, 0, calibration=base.calibration, threshold=threshold)
    update = node.train_round(base.model, None, cfg, round_num=1, seed=seed)
    if cfg.dp_enabled:
        shapes = {k: tuple(p.shape) for k, p in base.model.named_parameters()}
        update = node.send({**update, "metrics": {**update["metrics"], "epsilon": node.epsilon(cfg)}}, weight_shapes=shapes)

    local = copy.deepcopy(base.model)
    aggregate(local, [update], None, "fedavg", 1)
    after = node.evaluate(local, 1, calibration=base.calibration, threshold=threshold)
    return {
        "format": UPDATE_FORMAT,
        "cycle_id": package["cycle_id"],
        "base_version": package["base_version"],
        "site_id": site_id,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "payloads": {"update": update, "before": before, "after": after},
    }


def to_json(update: dict) -> str:
    return json.dumps(update, default=lambda a: np.asarray(a).tolist())


def check_update(update: dict, cycle_id: str, base_version: str, weight_shapes: Dict[str, tuple]) -> None:
    """Hub-side re-check of a received update file: the right cycle and model, and nothing off the allow-list."""
    if not isinstance(update, dict) or update.get("format") != UPDATE_FORMAT:
        raise ValueError("This is not a FedXAI site update file.")
    if update.get("cycle_id") != cycle_id or update.get("base_version") != base_version:
        raise ValueError(f"This update was trained for cycle {update.get('cycle_id')} on {update.get('base_version')}, "
                         f"not this cycle ({cycle_id} on {base_version}).")
    payloads = update.get("payloads")
    if not isinstance(payloads, dict) or set(payloads) != {"update", "before", "after"}:
        raise ValueError("The update file is incomplete.")
    try:
        check_payload(payloads["update"], weight_shapes)
        check_payload(payloads["before"])
        check_payload(payloads["after"])
    except EgressViolation as exc:
        raise ValueError(f"Rejected by the egress guard: {exc}") from exc
    if payloads["update"]["kind"] != "model_update" or {payloads["before"]["kind"], payloads["after"]["kind"]} != {"evaluation"}:
        raise ValueError("The update file has the wrong kind of content.")
    if len({update["site_id"], *(p["site_id"] for p in payloads.values())}) != 1:
        raise ValueError("The site id inside the update file is inconsistent.")


def combine(base: LoadedModel, updates: List[dict], hub: SiteNode, cfg: FederationConfig, registry) -> dict:
    """Average the site updates into the next model, gate it and register it. Returns the cycle result."""
    metric = HEADLINE_METRIC[cfg.task]
    threshold = base.threshold if cfg.task == "progression" else None
    model = copy.deepcopy(base.model)
    aggregate(model, [u["payloads"]["update"] for u in updates], None, "fedavg", len(updates))

    hub.prepare(base.preprocessor)
    old = hub.evaluate(base.model, 0, calibration=base.calibration, threshold=threshold)["metrics"]
    new = hub.evaluate(model, 1, calibration=base.calibration, threshold=threshold)["metrics"]

    checks = [{
        "check": f"this hospital's held-out {metric} vs {base.version_id}",
        "passed": bool(new.get(metric) is not None and old.get(metric) is not None and new[metric] >= old[metric] - cfg.gate_tolerance),
        "detail": f"{new.get(metric, float('nan')):.3f} vs {old.get(metric, float('nan')):.3f} (tolerance {cfg.gate_tolerance})",
    }]
    epsilons = {u["site_id"]: u["payloads"]["update"]["metrics"].get("epsilon") for u in updates}
    worst = max((e for e in epsilons.values() if e is not None), default=None)
    checks.append({
        "check": f"privacy budget epsilon <= {cfg.max_epsilon}",
        "passed": bool(cfg.dp_enabled and worst is not None and worst <= cfg.max_epsilon),
        "detail": "DP-SGD disabled (epsilon unbounded)" if not cfg.dp_enabled else f"largest site epsilon {worst:.2f} at delta {cfg.delta}",
    })
    gate = {"passed": all(c["passed"] for c in checks), "checks": checks, "compared_with": base.version_id}

    sites = {
        u["site_id"]: {**u["payloads"]["after"]["metrics"], "epsilon": epsilons[u["site_id"]],
                       "num_train": u["payloads"]["update"]["num_samples"],
                       f"before_{metric}": u["payloads"]["before"]["metrics"].get(metric)}
        for u in updates
    }
    entry = registry.register(
        task=cfg.task, model=model, preprocessor=base.preprocessor, decision_threshold=base.threshold,
        calibration=base.calibration, gate=gate,
        metrics={"consortium": new, "sites": sites, "hub_before": old},
        training={**{k: getattr(cfg, k) for k in TRAINING_KEYS}, "algorithm": "fedavg", "rounds": 1,
                  "site_ids": [u["site_id"] for u in updates], "remote_cycle": True},
    )
    return {"model_version": entry["version_id"], "model_status": entry["status"], "gate": gate,
            "hub": {"before": old, "after": new}, "sites": sites}
