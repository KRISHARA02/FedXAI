"""SHAP explanations for the structured-feature model (FR-09, FR-10).

Each clinical feature is one "player"; switching a feature off means replacing
its model inputs (standardised value and missing flag) with the reference
patient, which is the consortium average. The Shapley value of each feature is
estimated by sampling feature orderings (antithetic pairs, fixed seed):

    phi_j = E_order[ f(x with j and its predecessors) - f(x with only its predecessors) ]

Every sampled ordering telescopes, so the contributions always add up exactly to
f(x) - f(reference). Contributions are on the probability scale of the
explained class, e.g. +0.12 means "raises p(convert) by 12 points".
The fixed seed makes the explanation identical for identical input (FR-16).
"""

from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from ml.data.cohort import FEATURE_BY_NAME


def shapley_values(
    predict: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    reference: np.ndarray,
    groups: Sequence[Sequence[int]],
    num_orderings: int = 128,
    seed: int = 0,
) -> np.ndarray:
    """Estimate one Shapley value per group of input columns.

    predict maps a (rows, inputs) array to a (rows,) array of the explained output.
    """
    rng = np.random.RandomState(seed)
    num_groups = len(groups)
    orderings = []
    for _ in range(max(num_orderings // 2, 1)):
        order = rng.permutation(num_groups)
        orderings += [order, order[::-1]]

    # Row k of each block has the first k features of the ordering switched on.
    rows = np.repeat(reference[None, :], len(orderings) * (num_groups + 1), axis=0)
    for o, order in enumerate(orderings):
        block = rows[o * (num_groups + 1):(o + 1) * (num_groups + 1)]
        for k, group in enumerate(order, start=1):
            block[k:, list(groups[group])] = x[list(groups[group])]
    outputs = predict(rows).reshape(len(orderings), num_groups + 1)

    contributions = np.zeros(num_groups)
    marginal = np.diff(outputs, axis=1)
    for o, order in enumerate(orderings):
        contributions[order] += marginal[o]
    return contributions / len(orderings)


def _format_value(name: str, value) -> str:
    if value is None:
        return "not measured"
    feature = FEATURE_BY_NAME[name]
    if name == "sex":
        return "male" if value >= 0.5 else "female"
    if name == "apoe4":
        return {0: "no e4 allele", 1: "one e4 allele", 2: "two e4 alleles"}[int(round(value))]
    if feature.volumetric:
        return f"{value / 1000:.2f} cm3"
    if feature.unit == "pg/mL":
        return f"{value:.2f} pg/mL" if value < 10 else f"{value:.0f} pg/mL"
    if feature.unit == "mm":
        return f"{value:.2f} mm"
    if feature.unit == "years":
        return f"{value:.0f} years"
    return f"{value:g}"


def rank_contributions(names: List[str], values: np.ndarray, record: Dict[str, float]) -> List[Dict]:
    ranked = []
    for name, contribution in sorted(zip(names, values), key=lambda item: -abs(item[1])):
        raw = record.get(name)
        ranked.append({
            "feature": name,
            "label": FEATURE_BY_NAME[name].label,
            "value": raw,
            "display_value": _format_value(name, raw),
            "unit": FEATURE_BY_NAME[name].unit,
            "contribution": round(float(contribution), 4),
        })
    return ranked


def plain_language_summary(headline: str, risk: Optional[float], threshold: Optional[float], contributions: List[Dict],
                           min_effect: float = 0.01) -> str:
    """Short clinician summary: the estimate, the threshold, the strongest measured contributors and the
    missing-data limitation. It restates the model's weighting, not a cause."""
    parts = [f"{headline}."]
    if risk is not None and threshold is not None:
        side = "above" if risk >= threshold else "below"
        parts.append(f"Estimated probability {risk:.0%}, {side} the model's decision threshold of {threshold:.0%}.")
    measured = [c for c in contributions if c["value"] is not None and abs(c["contribution"]) >= min_effect]
    higher = [f"{c['label']} ({c['display_value']})" for c in measured if c["contribution"] > 0][:2]
    lower = [f"{c['label']} ({c['display_value']})" for c in measured if c["contribution"] < 0][:2]
    if higher:
        parts.append(f"Measured inputs that pushed the estimate higher: {' and '.join(higher)}.")
    if lower:
        parts.append(f"Pushed it lower: {' and '.join(lower)}.")
    if not higher and not lower:
        parts.append("No measured input moved the estimate by more than one point.")
    missing = [c["label"] for c in contributions if c["value"] is None]
    if missing:
        parts.append(f"{len(missing)} of {len(contributions)} inputs were not measured ({', '.join(missing)}); their "
                     "contributions reflect how the model handles missing inputs, not a clinical finding.")
    return " ".join(parts)
