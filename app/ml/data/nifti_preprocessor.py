"""3D NIfTI structural MRI Preprocessor for real neuroimaging datasets (ADNI / OASIS)."""

from typing import Optional, Tuple, Union
import numpy as np
import torch
import torch.nn.functional as F
import nibabel as nib
from ml.data.base import BaseMRIPreprocessor


class NiftiPreprocessor(BaseMRIPreprocessor):
    """3D structural MRI preprocessor for real NIfTI (.nii, .nii.gz) neuroimaging files."""

    def __init__(
        self,
        target_shape: Tuple[int, int, int, int] = (1, 32, 32, 32),
        normalization: str = "minmax",
        reorient_ras: bool = True,
        clip_percentiles: Optional[Tuple[float, float]] = (0.5, 99.5),
    ) -> None:
        """Initialize NIfTI Preprocessor.

        Args:
            target_shape: Target 4D tensor shape (Channels, Depth, Height, Width).
            normalization: Intensity normalization method ('minmax', 'zscore', or 'percentile').
            reorient_ras: If True, reorient volume to standard RAS (Right, Anterior, Superior) space.
            clip_percentiles: Lower and upper percentiles for outlier suppression before normalization.
        """
        self.target_shape = target_shape
        self.normalization = normalization.lower()
        self.reorient_ras = reorient_ras
        self.clip_percentiles = clip_percentiles

    def load_from_file(self, file_path: str) -> np.ndarray:
        """Load 3D NIfTI volume from filesystem and return as numpy array."""
        img = nib.load(file_path)
        if self.reorient_ras:
            img = nib.as_closest_canonical(img)
        data = img.get_fdata().astype(np.float32)
        return data

    def transform(self, mri: Union[str, np.ndarray, torch.Tensor]) -> torch.Tensor:
        """Preprocess 3D NIfTI volume into standardized PyTorch tensor of target_shape."""
        if isinstance(mri, str):
            volume = self.load_from_file(mri)
        elif isinstance(mri, torch.Tensor):
            volume = mri.detach().cpu().numpy()
        else:
            volume = np.asarray(mri, dtype=np.float32)

        # 1. Outlier clipping
        if self.clip_percentiles:
            p_low, p_high = np.percentile(volume, self.clip_percentiles)
            volume = np.clip(volume, p_low, p_high)

        # 2. Intensity Normalization
        if self.normalization == "minmax":
            v_min = float(volume.min())
            v_max = float(volume.max())
            denom = (v_max - v_min) if (v_max - v_min) > 0 else 1.0
            volume = (volume - v_min) / denom
        elif self.normalization == "zscore":
            mean = float(volume.mean())
            std = float(volume.std())
            std = std if std > 0 else 1.0
            volume = (volume - mean) / std
        elif self.normalization == "percentile":
            p99 = float(np.percentile(volume, 99))
            denom = p99 if p99 > 0 else 1.0
            volume = np.clip(volume / denom, 0.0, 1.0)

        # 3. Shape adaptation to 5D batch tensor (1, 1, D, H, W) for interpolation
        tensor = torch.from_numpy(volume.astype(np.float32))
        while tensor.ndim < 5:
            tensor = tensor.unsqueeze(0)

        # 4. Spatial 3D Trilinear Resampling to target dimensions
        target_spatial = self.target_shape[1:]  # (D, H, W)
        if tensor.shape[2:] != target_spatial:
            resampled = F.interpolate(
                tensor,
                size=target_spatial,
                mode="trilinear",
                align_corners=False,
            )
        else:
            resampled = tensor

        # Return 4D tensor (C, D, H, W)
        return resampled[0]
