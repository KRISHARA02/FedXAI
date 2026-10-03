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

from typing import Callable, Dict, List, Sequence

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


def plain_language_summary(headline: str, confidence: float, contributions: List[Dict], min_effect: float = 0.01) -> str:
    """Summary in the style of PRD section 5.2. It restates the model's weighting, not a cause.

    The contributions add up to (this patient's estimate - the average patient's estimate), so the
    summary leads with the measurements that moved the estimate in the direction it actually went.
    """
    net = sum(c["contribution"] for c in contributions)
    raising = [c for c in contributions if c["contribution"] >= min_effect]
    lowering = [c for c in contributions if c["contribution"] <= -min_effect]
    drivers, counter = (raising, lowering) if net >= 0 else (lowering, raising)

    def describe(items):
        return " and ".join(
            f"{c['label']} not measured ({c['contribution']:+.2f})" if c["value"] is None
            else f"{c['label']} of {c['display_value']} ({c['contribution']:+.2f})"
            for c in items
        )

    parts = [f"{headline}, confidence {confidence:.2f}."]
    if drivers:
        direction = "higher" if net >= 0 else "lower"
        parts.append(f"Compared with the average patient in the consortium, the estimate is {direction} mainly because of "
                     f"{describe(drivers[:2])}.")
        if len(drivers) > 2:
            parts.append(f"{describe(drivers[2:4])} {'contributes' if len(drivers[2:4]) == 1 else 'contribute'} further.")
    if counter:
        parts.append(f"{describe(counter[:2])} {'works' if len(counter) == 1 else 'work'} in the other direction.")
    if not drivers and not counter:
        parts.append("No single measurement moves the estimate by more than one point.")
    return " ".join(parts)
