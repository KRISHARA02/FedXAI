"""Egress guard (FR-17): the allow-list every outbound payload is checked against.

It runs on the site side, before a payload is handed to the transport, so a
payload is rejected before it leaves the hospital rather than after it arrives.

Allowed out of a site (PRD figure 9):
  - model weight updates (delta_weights), SCAFFOLD control-variate updates (delta_control)
  - the number of training samples
  - aggregate metrics (known names, numbers only; per-group counts for fairness)
  - harmonisation sums (counts, sums, sums of squares, X^T X, X^T y)
  - calibration sums: the gradient and Hessian of the site's validation loss for the
    1-2 calibration parameters, and per-threshold counts of validation patients
  - the Site Agent's heartbeat: fixed statuses, model version ids, timestamps, the names of
    failed readiness checks and of drifting inputs (ml/federated/site_agent.py); no free text
Everything else - strings, patient rows, unknown keys, arrays of an unexpected
shape - is rejected.
"""

import math
import re
from typing import Dict, Iterable, Optional, Tuple

import numpy as np

from ml.data.cohort import MODEL_FEATURES, VOLUMETRIC_FEATURES
from ml.evaluation.calibration import THRESHOLD_GRID


class EgressViolation(Exception):
    """An outbound payload contained something not on the allow-list."""


SITE_ID_PATTERN = re.compile(r"^[a-z0-9_]{1,40}$")

ALLOWED_KEYS = {
    "model_update": {"kind", "site_id", "round", "num_samples", "delta_weights", "delta_control", "metrics"},
    "evaluation": {"kind", "site_id", "round", "metrics", "group_counts"},
    "harmonisation_sums": {"kind", "site_id", "stage", "sums"},
    "calibration_sums": {"kind", "site_id", "stage", "sums"},
    "heartbeat": {"kind", "site_id", "agent_id", "agent_version", "online", "current_model_version",
                  "last_training_time", "last_successful_training", "data_readiness_status", "readiness_issues",
                  "drift_status", "drift_signals", "drift_features", "automation_enabled", "timestamp"},
}

HEARTBEAT_ENUMS = {
    "data_readiness_status": {"ready", "warning", "blocked", "unknown"},
    "drift_status": {"ok", "alert", "no_baseline", "unknown"},
}
HEARTBEAT_LISTS = {
    "readiness_issues": {"schema", "required_values", "value_ranges", "labelled_patients", "record_count",
                         "model_inputs", "missing_values", "unreadable"},
    "drift_signals": {"input_shift", "missing_pattern", "prediction_shift", "clinician_disagreement"},
}
VERSION_ID_PATTERN = re.compile(r"^(progression|staging|unified)-v\d{1,4}(\.\d{1,4})?$")  # v3 (older) or v3.1
TIMESTAMP_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(\+00:00|Z)$")

ALLOWED_METRICS = {
    "n", "positives", "pr_auc", "roc_auc", "recall_at_spec70", "threshold_at_spec70",
    "balanced_accuracy", "macro_f1", "train_loss", "local_steps", "epsilon",
    "recall_at_threshold", "specificity_at_threshold", "brier", "ece", "loss", "sensitivity", "specificity",
}
# Unified network: the risk head's scores per horizon, the same aggregate metrics as the progression model's.
ALLOWED_METRICS |= {f"risk{h}_{m}" for h in (12, 24) for m in (
    "n", "positives", "pr_auc", "roc_auc", "recall_at_spec70", "threshold_at_spec70", "brier",
    "recall_at_threshold", "specificity_at_threshold")}

HARMONISATION_STAGES = {
    "regression": (VOLUMETRIC_FEATURES, {"xtx": (3, 3), "xty": (3,), "n": ()}),
    "residual": (VOLUMETRIC_FEATURES, {"n": (), "sum": (), "sum_sq": ()}),
    "moments": (MODEL_FEATURES, {"n": (), "sum": (), "sum_sq": ()}),
}


def _check_number(value, where: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise EgressViolation(f"{where}: expected a number, got {type(value).__name__}")
    if not math.isfinite(float(value)):
        raise EgressViolation(f"{where}: non-finite number")


def _check_array(value, shape: Tuple[int, ...], where: str) -> None:
    array = np.asarray(value)
    if array.dtype.kind not in "fi":
        raise EgressViolation(f"{where}: expected a numeric array, got dtype {array.dtype}")
    if tuple(array.shape) != tuple(shape):
        raise EgressViolation(f"{where}: shape {tuple(array.shape)} is not the expected {tuple(shape)}")
    if not np.all(np.isfinite(array)):
        raise EgressViolation(f"{where}: non-finite values")


def _check_exact_keys(mapping, expected: Iterable[str], where: str) -> None:
    if not isinstance(mapping, dict):
        raise EgressViolation(f"{where}: expected a mapping")
    if set(mapping) != set(expected):
        extra = sorted(set(mapping) - set(expected))
        missing = sorted(set(expected) - set(mapping))
        raise EgressViolation(f"{where}: unexpected keys {extra}, missing keys {missing}")


def check_payload(payload: dict, weight_shapes: Optional[Dict[str, Tuple[int, ...]]] = None) -> None:
    """Raise EgressViolation unless every item in the payload is on the allow-list."""
    if not isinstance(payload, dict):
        raise EgressViolation("payload must be a mapping")
    kind = payload.get("kind")
    if kind not in ALLOWED_KEYS:
        raise EgressViolation(f"unknown payload kind {kind!r}")
    unknown = set(payload) - ALLOWED_KEYS[kind]
    if unknown:
        raise EgressViolation(f"keys not on the allow-list: {sorted(unknown)}")
    if not isinstance(payload.get("site_id"), str) or not SITE_ID_PATTERN.match(payload["site_id"]):
        raise EgressViolation("site_id must be a short lowercase identifier")

    if kind == "model_update":
        if weight_shapes is None:
            raise EgressViolation("model updates can only be checked against the known model shape")
        _check_number(payload["round"], "round")
        _check_number(payload["num_samples"], "num_samples")
        for field in ("delta_weights", "delta_control"):
            arrays = payload.get(field)
            if arrays is None and field == "delta_control":
                continue
            _check_exact_keys(arrays, weight_shapes, field)
            for name, shape in weight_shapes.items():
                _check_array(arrays[name], shape, f"{field}.{name}")
        _check_metrics(payload.get("metrics", {}))

    elif kind == "evaluation":
        _check_number(payload["round"], "round")
        _check_metrics(payload.get("metrics", {}))
        for group, counts in (payload.get("group_counts") or {}).items():
            if not isinstance(group, str) or not re.match(r"^(education|sex) [a-z0-9 <+\-]{1,20}$", group):
                raise EgressViolation(f"group_counts: unknown group {group!r}")
            _check_exact_keys(counts, {"tp", "positives"}, f"group_counts.{group}")
            for key, value in counts.items():
                _check_number(value, f"group_counts.{group}.{key}")

    elif kind == "calibration_sums":
        _check_calibration(payload.get("stage"), payload["sums"])

    elif kind == "heartbeat":
        _check_heartbeat(payload)

    else:
        stage = payload.get("stage")
        if stage not in HARMONISATION_STAGES:
            raise EgressViolation(f"unknown harmonisation stage {stage!r}")
        features, fields = HARMONISATION_STAGES[stage]
        _check_exact_keys(payload["sums"], features, "sums")
        for feature in features:
            _check_exact_keys(payload["sums"][feature], fields, f"sums.{feature}")
            for field, shape in fields.items():
                value = payload["sums"][feature][field]
                if shape:
                    _check_array(value, shape, f"sums.{feature}.{field}")
                else:
                    _check_number(value, f"sums.{feature}.{field}")


def _check_heartbeat(payload: dict) -> None:
    _check_exact_keys(payload, ALLOWED_KEYS["heartbeat"], "heartbeat")
    if payload["agent_id"] != f"agent-{payload['site_id']}":
        raise EgressViolation("agent_id must name the sending site's agent")
    if not isinstance(payload["agent_version"], str) or not re.match(r"^\d{1,3}\.\d{1,3}$", payload["agent_version"]):
        raise EgressViolation("agent_version must look like 1.0")
    for field in ("online", "automation_enabled"):
        if not isinstance(payload[field], bool):
            raise EgressViolation(f"{field} must be true or false")
    for field, allowed in HEARTBEAT_ENUMS.items():
        if payload[field] not in allowed:
            raise EgressViolation(f"{field}: {payload[field]!r} is not an allowed status")
    for field, allowed in HEARTBEAT_LISTS.items():
        values = payload[field]
        if not isinstance(values, list) or any(v not in allowed for v in values):
            raise EgressViolation(f"{field}: only known codes are allowed")
    features = payload["drift_features"]
    if not isinstance(features, list) or any(f not in MODEL_FEATURES for f in features):
        raise EgressViolation("drift_features: only model input names are allowed")
    versions = payload["current_model_version"]
    if not isinstance(versions, dict) or set(versions) - {"unified", "progression", "staging"}:
        raise EgressViolation("current_model_version: one entry per task")
    for task, version in versions.items():
        if version is not None and (not isinstance(version, str) or not VERSION_ID_PATTERN.match(version)):
            raise EgressViolation(f"current_model_version.{task}: not a model version id")
    for field in ("last_training_time", "last_successful_training", "timestamp"):
        value = payload[field]
        if value is None and field != "timestamp":
            continue
        if not isinstance(value, str) or not TIMESTAMP_PATTERN.match(value):
            raise EgressViolation(f"{field}: expected a UTC timestamp")


def _check_calibration(stage, sums) -> None:
    if stage == "newton":
        _check_exact_keys(sums, {"n", "grad", "hess"}, "sums")
        _check_number(sums["n"], "sums.n")
        size = len(np.atleast_1d(np.asarray(sums["grad"])))
        if size not in (1, 2):
            raise EgressViolation("sums.grad: calibration has one or two parameters")
        _check_array(sums["grad"], (size,), "sums.grad")
        _check_array(sums["hess"], (size, size), "sums.hess")
    elif stage == "threshold":
        _check_exact_keys(sums, {"n", "positives_at_or_above", "negatives_at_or_above"}, "sums")
        _check_number(sums["n"], "sums.n")
        for field in ("positives_at_or_above", "negatives_at_or_above"):
            _check_array(sums[field], (len(THRESHOLD_GRID),), f"sums.{field}")
            counts = np.asarray(sums[field], dtype=float)
            if np.any(counts < 0) or np.any(counts != np.round(counts)):
                raise EgressViolation(f"sums.{field}: expected non-negative whole counts")
    else:
        raise EgressViolation(f"unknown calibration stage {stage!r}")


def _check_metrics(metrics) -> None:
    if not isinstance(metrics, dict):
        raise EgressViolation("metrics must be a mapping")
    for name, value in metrics.items():
        if name not in ALLOWED_METRICS:
            raise EgressViolation(f"metric {name!r} is not on the allow-list")
        _check_number(value, f"metrics.{name}")
