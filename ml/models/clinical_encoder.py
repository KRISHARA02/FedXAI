"""Multi-Layer Perceptron (MLP) Clinical and Cognitive Feature Encoder for FedXAI."""

from typing import List, Optional
import torch
import torch.nn as nn
from ml.models.base import BaseClinicalNet


class ClinicalEncoder(BaseClinicalNet):
    """Multi-Layer Perceptron (MLP) Clinical Feature Encoder."""

    def __init__(
        self,
        in_features: int = 7,
        hidden_dims: Optional[List[int]] = None,
        feature_dim: int = 32,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.feature_dim = feature_dim
        self.hidden_dims = hidden_dims or [64, 32]

        layers: List[nn.Module] = []
        curr_dim = in_features

        for h_dim in self.hidden_dims:
            layers.append(nn.Linear(curr_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.LeakyReLU(negative_slope=0.1, inplace=True))
            layers.append(nn.Dropout(p=dropout))
            curr_dim = h_dim

        layers.append(nn.Linear(curr_dim, feature_dim))
        layers.append(nn.BatchNorm1d(feature_dim))
        layers.append(nn.LeakyReLU(negative_slope=0.1, inplace=True))

        self.encoder_mlp = nn.Sequential(*layers)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder_mlp(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.extract_features(x)
