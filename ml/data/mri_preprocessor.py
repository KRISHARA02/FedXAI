"""MRI volume preprocessor implementation for FedXAI."""

from typing import Union
import numpy as np
import torch
from ml.data.base import BaseMRIPreprocessor


class MRIPreprocessor(BaseMRIPreprocessor):
    """3D Structural MRI preprocessing pipeline supporting intensity scaling and tensor formatting."""

    def __init__(self, normalization: str = "minmax") -> None:
        """Initialize MRI Preprocessor.

        Args:
            normalization: Intensity normalization method ('minmax' or 'zscore').
        """
        if normalization not in ("minmax", "zscore", "none"):
            raise ValueError(f"Unsupported normalization method: '{normalization}'. Choose 'minmax', 'zscore', or 'none'.")
        self.normalization = normalization

    def transform(self, mri: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
        """Apply normalization, channel dimension formatting, and float32 casting.

        Args:
            mri: 3D or 4D MRI array/tensor of shape (D, H, W) or (C, D, H, W).

        Returns:
            Preprocessed torch.Tensor of shape (C, D, H, W) and dtype torch.float32.
        """
        if isinstance(mri, np.ndarray):
            tensor = torch.from_numpy(mri).float()
        else:
            tensor = mri.float()

        # Ensure 4D shape: (Channels, Depth, Height, Width)
        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)
        elif tensor.ndim != 4:
            raise ValueError(f"Expected 3D or 4D MRI input, got tensor with shape {tuple(tensor.shape)}")

        # Perform intensity normalization
        if self.normalization == "minmax":
            min_val = tensor.min()
            max_val = tensor.max()
            if max_val > min_val:
                tensor = (tensor - min_val) / (max_val - min_val)
        elif self.normalization == "zscore":
            std = tensor.std()
            if std > 0:
                tensor = (tensor - tensor.mean()) / std

        return tensor
