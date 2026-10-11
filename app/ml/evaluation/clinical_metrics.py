"""Imbalance-aware metrics required by PRD section 8.

Progressive MCI is a minority class, so accuracy and ROC-AUC are not headline
metrics. The progression task is judged by PR-AUC and by recall at a
specificity floor of 0.70; the staging baseline by balanced accuracy.
"""

from typing import Dict, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, roc_auc_score

EDUCATION_BANDS = [("< 12 years", 0, 12), ("12-15 years", 12, 16), ("16+ years", 16, 100)]


def recall_at_specificity(y_true: np.ndarray, scores: np.ndarray, min_specificity: float = 0.70) -> Tuple[float, float]:
    """Highest recall achievable while specificity stays >= min_specificity, and its threshold."""
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    negatives = scores[y_true == 0]
    positives = scores[y_true == 1]
    if len(negatives) == 0 or len(positives) == 0:
        return float("nan"), 0.5
    best_recall, best_threshold = 0.0, 1.0
    for threshold in np.unique(np.concatenate([scores, [1.0]])):
        specificity = float(np.mean(negatives < threshold))
        if specificity >= min_specificity:
            recall = float(np.mean(positives >= threshold))
            if recall > best_recall or (recall == best_recall and threshold < best_threshold):
                best_recall, best_threshold = recall, float(threshold)
    return best_recall, best_threshold


def progression_metrics(y_true: np.ndarray, p_convert: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    metrics = {"n": float(len(y_true)), "positives": float(y_true.sum())}
    if 0 < y_true.sum() < len(y_true):
        recall, threshold = recall_at_specificity(y_true, p_convert)
        metrics.update({
            "pr_auc": float(average_precision_score(y_true, p_convert)),
            "roc_auc": float(roc_auc_score(y_true, p_convert)),
            "recall_at_spec70": recall,
            "threshold_at_spec70": threshold,
        })
    return metrics


def staging_metrics(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(probs).argmax(axis=1)
    return {
        "n": float(len(y_true)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        **({"roc_auc": float(roc_auc_score(y_true, probs, multi_class="ovr")),  # macro one-vs-rest
            "pr_auc": float(average_precision_score(np.eye(np.asarray(probs).shape[1])[y_true], probs, average="macro"))}
           if len(np.unique(y_true)) == np.asarray(probs).shape[1] else {}),
    }


def group_recall_counts(y_true: np.ndarray, y_pred: np.ndarray, education: np.ndarray, sex: np.ndarray) -> Dict[str, Dict[str, float]]:
    """True-positive and positive counts per fairness stratum. Counts, not rows, leave the site."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    groups = {}
    for label, low, high in EDUCATION_BANDS:
        mask = (education >= low) & (education < high) & (y_true == 1)
        groups[f"education {label}"] = {"tp": float((y_pred[mask] == 1).sum()), "positives": float(mask.sum())}
    for label, value in (("female", 0), ("male", 1)):
        mask = (sex == value) & (y_true == 1)
        groups[f"sex {label}"] = {"tp": float((y_pred[mask] == 1).sum()), "positives": float(mask.sum())}
    return groups
