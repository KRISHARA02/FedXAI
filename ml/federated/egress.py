"""Egress guard (FR-17): the allow-list every outbound payload is checked against.

It runs on the site side, before a payload is handed to the transport, so a
payload is rejected before it leaves the hospital rather than after it arrives.

Allowed out of a site (PRD figure 9):
  - model weight updates (delta_weights), SCAFFOLD control-variate updates (delta_control)
  - the number of training samples
  - aggregate metrics (known names, numbers only; per-group counts for fairness)
  - harmonisation sums (counts, sums, sums of squares, X^T X, X^T y)
Everything else - strings, patient rows, unknown keys, arrays of an unexpected
shape - is rejected.
"""

import math
import re
from typing import Dict, Iterable, Optional, Tuple

import numpy as np

from ml.data.cohort import MODEL_FEATURES, VOLUMETRIC_FEATURES


class EgressViolation(Exception):
    """An outbound payload contained something not on the allow-list."""


SITE_ID_PATTERN = re.compile(r"^[a-z0-9_]{1,40}$")

ALLOWED_KEYS = {
    "model_update": {"kind", "site_id", "round", "num_samples", "delta_weights", "delta_control", "metrics"},
    "evaluation": {"kind", "site_id", "round", "metrics", "group_counts"},
    "harmonisation_sums": {"kind", "site_id", "stage", "sums"},
}

ALLOWED_METRICS = {
    "n", "positives", "pr_auc", "roc_auc", "recall_at_spec70", "threshold_at_spec70",
    "balanced_accuracy", "macro_f1", "train_loss", "local_steps", "epsilon",
}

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


def _check_metrics(metrics) -> None:
    if not isinstance(metrics, dict):
        raise EgressViolation("metrics must be a mapping")
    for name, value in metrics.items():
        if name not in ALLOWED_METRICS:
            raise EgressViolation(f"metric {name!r} is not on the allow-list")
        _check_number(value, f"metrics.{name}")
