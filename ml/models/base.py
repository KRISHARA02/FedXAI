"""Abstract Base Classes for Neural Network Models in FedXAI."""

from abc import ABC, abstractmethod
import torch
import torch.nn as nn


class BaseMRIEncoder(nn.Module, ABC):
    """Abstract base class for 3D MRI feature extraction encoders."""

    @abstractmethod
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract spatial feature embedding vector from input 3D MRI volume.

        Args:
            x: Input 3D MRI tensor of shape (Batch, Channels, Depth, Height, Width).

        Returns:
            Extracted feature tensor of shape (Batch, Feature_Dim).
        """
        pass

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass extracting feature embedding."""
        pass


class BaseClinicalNet(nn.Module, ABC):
    """Abstract base class for clinical and cognitive tabular feature neural networks."""

    @abstractmethod
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract feature representation from tabular clinical metrics.

        Args:
            x: Input tabular tensor of shape (Batch, Num_Features).

        Returns:
            Extracted feature tensor of shape (Batch, Feature_Dim).
        """
        pass

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass extracting clinical feature embedding."""
        pass


class BaseMultimodalFusionModel(nn.Module, ABC):
    """Abstract base class for multimodal fusion network combining MRI and clinical features."""

    @abstractmethod
    def forward(self, mri: torch.Tensor, clinical: torch.Tensor) -> torch.Tensor:
        """Perform multimodal fusion and produce Alzheimer's diagnosis classification logits.

        Args:
            mri: Input 3D MRI tensor.
            clinical: Input tabular clinical tensor.

        Returns:
            Classification logits tensor of shape (Batch, Num_Classes).
        """
        pass
