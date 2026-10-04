"""3D Convolutional Neural Network (3D CNN) MRI Encoder for FedXAI."""

from typing import List, Optional, Tuple, Union
import torch
import torch.nn as nn
from ml.models.base import BaseMRIEncoder


class MRIConvBlock3D(nn.Module):
    """3D Convolutional block: Conv3d -> BatchNorm3d -> LeakyReLU -> MaxPool3d."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        pool_kernel: int = 2,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, bias=False)
        self.bn = nn.BatchNorm3d(out_channels)
        self.act = nn.LeakyReLU(negative_slope=0.1, inplace=True)
        self.pool = nn.MaxPool3d(kernel_size=pool_kernel, stride=pool_kernel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of 3D Conv Block."""
        return self.pool(self.act(self.bn(self.conv(x))))


class MRIEncoder(BaseMRIEncoder):
    """3D CNN MRI Feature Encoder."""

    def __init__(
        self,
        in_channels: int = 1,
        channels_list: Optional[List[int]] = None,
        feature_dim: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.feature_dim = feature_dim
        self.channels_list = channels_list or [16, 32, 64, 128]

        blocks: List[nn.Module] = []
        curr_channels = in_channels
        for out_channels in self.channels_list:
            blocks.append(MRIConvBlock3D(curr_channels, out_channels))
            curr_channels = out_channels

        self.features = nn.Sequential(*blocks)
        self.global_pool = nn.AdaptiveAvgPool3d((1, 1, 1))

        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(self.channels_list[-1], feature_dim),
            nn.BatchNorm1d(feature_dim),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract spatial feature embedding vector from 3D MRI volume."""
        conv_out = self.features(x)
        pooled = self.global_pool(conv_out)
        embedding = self.projection(pooled)
        return embedding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass extracting feature embedding."""
        return self.extract_features(x)
