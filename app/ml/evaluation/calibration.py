"""Probability calibration and the operating threshold, fitted on validation patients.

The model is trained with a class-weighted loss (so converters are not ignored), which
makes its raw probabilities overstate conversion. Calibration maps the model's outputs
(logits z) to probabilities that match observed frequencies:

    progression (2 classes)  Platt scaling        p(convert) = sigmoid(a * (z1 - z0) + b)
    staging (3 classes)      temperature scaling  p = softmax(a * z)

Both keep the ranking of patients (a > 0), so PR-AUC and balanced accuracy do not change.
They are fitted by Newton's method on the pooled validation log-likelihood: each site
sends only the gradient and Hessian of its own validation loss at the current
parameters (two or six numbers per step), never a patient row.

The progression threshold is then chosen on the same validation patients: the lowest
calibrated probability whose pooled specificity is at least 0.70. Each site sends, for a
fixed grid of thresholds, how many of its validation converters and non-converters score
at or above it. Test patients are not used for either step.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.special import expit, softmax

THRESHOLD_GRID = np.round(np.linspace(0.0, 1.0, 201), 3)  # steps of 0.005
TARGET_SPECIFICITY = 0.70


UNIFIED_PARTS = ("stage", "risk12", "risk24")


def identity(task: str) -> dict:
    """Calibration that leaves the model's own probabilities unchanged."""
    if task == "progression":
        return {"method": "platt", "params": [1.0, 0.0]}
    if task == "unified":  # temperature for the stage head, Platt for each risk horizon
        return {"method": "unified", "stage": identity("staging"),
                "risk12": identity("progression"), "risk24": identity("progression")}
    return {"method": "temperature", "params": [1.0]}


def unified_part(logits: np.ndarray, part: str) -> np.ndarray:
    """The unified network's logits for one part, in the layout the per-part calibration expects.

    stage: the three stage logits; risk12 / risk24: [0, z] so that Platt's z1 - z0 is the risk logit."""
    z = np.asarray(logits, dtype=float)
    if part == "stage":
        return z[:, :3]
    column = z[:, 3 if part == "risk12" else 4]
    return np.column_stack([np.zeros(len(z)), column])


def apply_risk(logits: np.ndarray, calibration: Optional[dict]) -> np.ndarray:
    """Unified network: calibrated (p 12 months, p 24 months) per patient; p24 >= p12 always."""
    p12 = apply(unified_part(logits, "risk12"), calibration and calibration["risk12"])[:, 1]
    p24 = apply(unified_part(logits, "risk24"), calibration and calibration["risk24"])[:, 1]
    return np.column_stack([p12, np.maximum(p24, p12)])


def apply(logits: np.ndarray, calibration: Optional[dict]) -> np.ndarray:
    """Calibrated class probabilities, one row per patient (for the unified network: the stage probabilities)."""
    z = np.asarray(logits, dtype=float)
    if z.shape[1] == 5:  # unified network: stage head only
        return apply(unified_part(z, "stage"), calibration and calibration.get("stage"))
    if not calibration:
        return softmax(z, axis=1)
    params = calibration["params"]
    if calibration["method"] == "platt":
        p = expit(params[0] * (z[:, 1] - z[:, 0]) + params[1])
        return np.column_stack([1.0 - p, p])
    return softmax(params[0] * z, axis=1)


def newton_sums(logits: np.ndarray, y: np.ndarray, calibration: dict) -> Dict[str, object]:
    """Gradient and Hessian of this site's validation negative log-likelihood."""
    z = np.asarray(logits, dtype=float)
    y = np.asarray(y).astype(int)
    params = calibration["params"]
    if calibration["method"] == "platt":
        X = np.column_stack([z[:, 1] - z[:, 0], np.ones(len(z))])
        p = expit(X @ np.asarray(params))
        grad = X.T @ (p - y)
        hess = (X * (p * (1 - p))[:, None]).T @ X
    else:
        P = softmax(params[0] * z, axis=1)
        mean_z = (P * z).sum(axis=1)
        grad = np.array([np.sum(mean_z - z[np.arange(len(z)), y])])
        hess = np.array([[np.sum((P * z ** 2).sum(axis=1) - mean_z ** 2)]])
    return {"n": float(len(y)), "grad": grad.tolist(), "hess": hess.tolist()}


def newton_step(calibration: dict, site_sums: List[dict]) -> Tuple[dict, float]:
    """One Newton step on the pooled sums; returns the new calibration and the step size."""
    grad = sum(np.asarray(s["grad"], dtype=float) for s in site_sums)
    hess = sum(np.asarray(s["hess"], dtype=float) for s in site_sums)
    step = np.linalg.solve(hess + 1e-6 * np.eye(len(grad)), grad)
    params = np.asarray(calibration["params"], dtype=float) - step
    params[0] = max(params[0], 1e-3)  # keep the mapping increasing
    return {"method": calibration["method"], "params": params.tolist()}, float(np.max(np.abs(step)))


def threshold_counts(p_convert: np.ndarray, y: np.ndarray) -> Dict[str, object]:
    """Per grid threshold: how many validation converters / non-converters score at or above it."""
    p = np.asarray(p_convert, dtype=float)
    y = np.asarray(y).astype(int)
    return {
        "n": float(len(y)),
        "positives_at_or_above": [float(np.sum(p[y == 1] >= t)) for t in THRESHOLD_GRID],
        "negatives_at_or_above": [float(np.sum(p[y == 0] >= t)) for t in THRESHOLD_GRID],
    }


def choose_threshold(site_counts: List[dict], target_specificity: float = TARGET_SPECIFICITY) -> float:
    """Lowest grid threshold whose pooled validation specificity is at least the target."""
    negatives = sum(np.asarray(c["negatives_at_or_above"], dtype=float) for c in site_counts)
    total = negatives[0]  # every score is >= 0
    if total == 0:
        return 0.5
    specificity = 1.0 - negatives / total
    return float(THRESHOLD_GRID[int(np.argmax(specificity >= target_specificity))])


def brier_score(y: np.ndarray, p_convert: np.ndarray) -> float:
    return float(np.mean((np.asarray(p_convert, dtype=float) - np.asarray(y, dtype=float)) ** 2))


def expected_calibration_error(y: np.ndarray, p_convert: np.ndarray, bins: int = 10) -> float:
    """Average gap between predicted and observed conversion over 10 equal-width bins."""
    p = np.asarray(p_convert, dtype=float)
    y = np.asarray(y, dtype=float)
    which = np.minimum((p * bins).astype(int), bins - 1)
    gap = 0.0
    for b in range(bins):
        inside = which == b
        if inside.any():
            gap += inside.mean() * abs(p[inside].mean() - y[inside].mean())
    return float(gap)
