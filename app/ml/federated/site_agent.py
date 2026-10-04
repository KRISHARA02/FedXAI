"""FedXAI Site Agent: the bounded local service of one hospital (data / execution plane).

It runs inside the hospital, next to the hospital's records, and does a fixed set of things:

    readiness   check the local records before they are used for training: schema, required
                values, impossible (out-of-range) values, enough labelled patients, unexpected
                changes in the number of records, compatibility with the deployed model's inputs
    profile     summarise the local inputs (mean, spread, share missing per input); the summary
                stays at the hospital and is only compared with an earlier one
    drift       compare the current profile with the one saved when the hospital last trained;
                alert only, it never rolls back or retrains on its own
    heartbeat   operational status for the federation: statuses, version ids, timestamps and the
                names of failed checks. It goes through the egress guard like every other payload

It never diagnoses, never sends patient rows, and never activates, signs or publishes a model.
The thresholds below are monitoring defaults, kept in one place (AgentPolicy).
"""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ml.data.cohort import FEATURES, MODEL_FEATURES, REQUIRED_FEATURES
from ml.federated.egress import check_payload

AGENT_VERSION = "1.0"

# Names of the readiness checks, also the only issue codes a heartbeat may carry.
CHECKS = ("schema", "required_values", "value_ranges", "labelled_patients", "record_count", "model_inputs", "missing_values")
DRIFT_SIGNALS = ("input_shift", "missing_pattern", "prediction_shift", "clinician_disagreement")


@dataclass(frozen=True)
class AgentPolicy:
    max_required_missing: float = 0.10   # share of records without a required value (age, sex, education, MMSE)
    max_missing_values: float = 0.50     # share of model inputs missing overall: a warning (same limit as an assessment)
    min_labelled: int = 20               # labelled MCI patients needed for the progression task, with both outcomes
    max_record_change: float = 0.50      # change in record count since the last training that needs confirmation
    drift_shift: float = 0.25            # change in an input's mean, in units of its earlier spread
    drift_missing: float = 0.15          # change in the share of an input that is missing
    drift_prediction: float = 0.10       # change in the mean predicted risk between two periods
    drift_disagreement: float = 0.30     # share of clinician feedback that disagrees with the model
    drift_min_feedback: int = 10         # feedback needed before disagreement is judged


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _check(name: str, passed: bool, detail: str, blocking: bool = True) -> dict:
    return {"check": name, "passed": bool(passed), "blocking": blocking, "detail": detail}


def check_readiness(records: pd.DataFrame, baseline_count: Optional[int] = None,
                    model_features: Optional[List[str]] = None, policy: AgentPolicy = AgentPolicy()) -> dict:
    """Is this hospital's data fit to train on? `blocked` means: do not train until resolved."""
    checks = []
    needed = set(MODEL_FEATURES) | {"diagnosis", "converted_24m"}
    absent = sorted(needed - set(records.columns))
    checks.append(_check("schema", not absent, f"missing columns: {', '.join(absent)}" if absent else "all model inputs present"))
    if absent:
        return _verdict(checks, len(records))

    required = {n: float(records[n].isna().mean()) for n in REQUIRED_FEATURES}
    worst = max(required, key=required.get)
    checks.append(_check("required_values", required[worst] <= policy.max_required_missing,
                         f"{worst} missing in {required[worst]:.0%} of records (limit {policy.max_required_missing:.0%})"))

    out_of_range = {}
    for f in FEATURES:
        if f.name in records:
            values = pd.to_numeric(records[f.name], errors="coerce")
            bad = int(((values < f.low) | (values > f.high)).sum())
            if bad:
                out_of_range[f.name] = bad
    checks.append(_check("value_ranges", not out_of_range,
                         "; ".join(f"{n}: {c} impossible values" for n, c in out_of_range.items()) or "all values within accepted ranges"))

    labels = records.loc[records["diagnosis"] == "MCI", "converted_24m"].dropna()
    both = labels.nunique() == 2
    checks.append(_check("labelled_patients", len(labels) >= policy.min_labelled and both,
                         f"{len(labels)} MCI patients with a 24-month outcome ({int(labels.sum()) if len(labels) else 0} converters)"))

    if baseline_count:
        change = abs(len(records) - baseline_count) / baseline_count
        checks.append(_check("record_count", change <= policy.max_record_change,
                             f"{len(records)} records, {baseline_count} at the last training ({change:+.0%})"
                             if change else f"{len(records)} records, unchanged since the last training"))
    else:
        checks.append(_check("record_count", True, f"{len(records)} records; no earlier training to compare with"))

    if model_features is not None:
        missing_inputs = [n for n in model_features if n not in records]
        checks.append(_check("model_inputs", not missing_inputs,
                             f"active model needs {', '.join(missing_inputs)}" if missing_inputs else "matches the active model's inputs"))

    overall = float(records[MODEL_FEATURES].isna().mean().mean())
    checks.append(_check("missing_values", overall <= policy.max_missing_values,
                         f"{overall:.0%} of model inputs missing", blocking=False))
    return _verdict(checks, len(records), labelled=len(labels))


def _verdict(checks: List[dict], count: int, labelled: Optional[int] = None) -> dict:
    blocked = [c["check"] for c in checks if not c["passed"] and c["blocking"]]
    warnings = [c["check"] for c in checks if not c["passed"] and not c["blocking"]]
    status = "blocked" if blocked else "warning" if warnings else "ready"
    return {"status": status, "issues": blocked + warnings, "checks": checks, "record_count": count,
            "labelled": labelled, "checked_at": _now()}


def local_profile(records: pd.DataFrame) -> Dict[str, dict]:
    """Per-input summary used only for drift detection at this hospital (never sent)."""
    profile = {}
    for name in MODEL_FEATURES:
        if name not in records:
            continue
        values = pd.to_numeric(records[name], errors="coerce")
        profile[name] = {"mean": None if values.isna().all() else float(values.mean()),
                         "std": None if values.notna().sum() < 2 else float(values.std()),
                         "missing": float(values.isna().mean())}
    return profile


def check_drift(current: Dict[str, dict], baseline: Optional[Dict[str, dict]], policy: AgentPolicy = AgentPolicy(),
                predictions: Optional[dict] = None, feedback: Optional[dict] = None) -> dict:
    """Alert-only comparison of the current local data with the profile saved at the last training.

    `predictions`: {"earlier": mean risk, "recent": mean risk} from this node's assessments.
    `feedback`: {"total": n, "disagree": n} recent clinician feedback.
    """
    if not baseline:
        return {"status": "no_baseline", "signals": [], "checked_at": _now()}
    signals = []
    for name, now in current.items():
        then = baseline.get(name)
        if not then:
            continue
        if now["mean"] is not None and then["mean"] is not None and then["std"]:
            shift = abs(now["mean"] - then["mean"]) / then["std"]
            if shift > policy.drift_shift:
                signals.append({"signal": "input_shift", "feature": name, "value": round(shift, 3)})
        change = abs(now["missing"] - then["missing"])
        if change > policy.drift_missing:
            signals.append({"signal": "missing_pattern", "feature": name, "value": round(change, 3)})
    if predictions and predictions.get("earlier") is not None and predictions.get("recent") is not None:
        change = abs(predictions["recent"] - predictions["earlier"])
        if change > policy.drift_prediction:
            signals.append({"signal": "prediction_shift", "feature": None, "value": round(change, 3)})
    if feedback and feedback.get("total", 0) >= policy.drift_min_feedback:
        rate = feedback["disagree"] / feedback["total"]
        if rate > policy.drift_disagreement:
            signals.append({"signal": "clinician_disagreement", "feature": None, "value": round(rate, 3)})
    return {"status": "alert" if signals else "ok", "signals": signals, "checked_at": _now()}


def heartbeat(site_id: str, readiness: dict, drift: dict, active_versions: Dict[str, Optional[str]],
              last_training: Optional[str], last_successful_training: Optional[str], automation_enabled: bool) -> dict:
    """The operational status a Site Agent reports, checked against the egress allow-list before it leaves."""
    payload = {
        "kind": "heartbeat",
        "site_id": site_id,
        "agent_id": f"agent-{site_id}",
        "agent_version": AGENT_VERSION,
        "online": True,
        "current_model_version": dict(active_versions),
        "last_training_time": last_training,
        "last_successful_training": last_successful_training,
        "data_readiness_status": readiness["status"],
        "readiness_issues": list(readiness["issues"]),
        "drift_status": drift["status"],
        "drift_signals": sorted({s["signal"] for s in drift["signals"]}),
        "drift_features": sorted({s["feature"] for s in drift["signals"] if s["feature"]}),
        "automation_enabled": bool(automation_enabled),
        "timestamp": _now(),
    }
    check_payload(payload)
    return payload


def policy_dict(policy: AgentPolicy = AgentPolicy()) -> dict:
    return asdict(policy)


def mean_or_none(values) -> Optional[float]:
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None
