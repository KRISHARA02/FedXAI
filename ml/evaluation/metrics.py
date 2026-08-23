"""Diagnostic performance metric computer for FedXAI."""

from typing import Dict, List, Optional, Union
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from ml.evaluation.base import BaseEvaluator


class MetricEvaluator(BaseEvaluator):
    """Evaluator computing multi-class diagnostic metrics: Accuracy, Precision, Recall, F1, and ROC-AUC."""

    def evaluate(
        self,
        y_true: Union[np.ndarray, List[int]],
        y_pred: Union[np.ndarray, List[int]],
        y_prob: Optional[Union[np.ndarray, List[List[float]]]] = None,
    ) -> Dict[str, float]:
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)

        metrics = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
            "f1_score": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "roc_auc": 0.0,
        }

        if y_prob is not None:
            y_prob = np.array(y_prob)
            try:
                num_classes = y_prob.shape[1] if y_prob.ndim == 2 else 1
                if num_classes > 2:
                    auc = roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
                else:
                    auc = roc_auc_score(y_true, y_prob[:, 1] if y_prob.ndim == 2 else y_prob)
                metrics["roc_auc"] = float(auc)
            except ValueError:
                metrics["roc_auc"] = 0.0

        return metrics


def compute_metrics(
    y_true: Union[np.ndarray, List[int]],
    y_pred: Union[np.ndarray, List[int]],
    y_prob: Optional[Union[np.ndarray, List[List[float]]]] = None,
) -> Dict[str, float]:
    evaluator = MetricEvaluator()
    return evaluator.evaluate(y_true, y_pred, y_prob)
