"""Abstract Base Classes for Evaluation and Metrics in FedXAI."""

from abc import ABC, abstractmethod
from typing import Any, Dict
import numpy as np


class BaseEvaluator(ABC):
    """Abstract base class for diagnostic performance metric evaluation."""

    @abstractmethod
    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
        """Compute diagnostic evaluation metrics.

        Args:
            y_true: True class labels array.
            y_pred: Predicted class labels array.
            y_prob: Predicted class probability matrix.

        Returns:
            Dictionary of computed performance metrics.
        """
        pass
