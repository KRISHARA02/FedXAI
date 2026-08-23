"""Abstract Base Classes for Training Engines in FedXAI."""

from abc import ABC, abstractmethod
from typing import Any, Dict


class BaseTrainer(ABC):
    """Abstract base class for model training and validation."""

    @abstractmethod
    def train_epoch(self) -> Dict[str, float]:
        """Execute one training epoch.

        Returns:
            Dictionary containing epoch training loss and performance metrics.
        """
        pass

    @abstractmethod
    def validate(self) -> Dict[str, float]:
        """Execute model evaluation on validation dataset split.

        Returns:
            Dictionary containing validation loss and metrics.
        """
        pass
