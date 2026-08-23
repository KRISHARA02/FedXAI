"""MRI Classification Head and Full End-to-End MRI Network for FedXAI."""

from typing import Dict, Optional, Tuple, Union
import torch
import torch.nn as nn
from ml.models.mri_encoder import MRIEncoder


class MRIClassifier(nn.Module):
    """Classification head mapping MRI feature embeddings to diagnostic class logits."""

    def __init__(self, feature_dim: int = 128, num_classes: int = 3, dropout: float = 0.2) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 2),
            nn.BatchNorm1d(feature_dim // 2),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(feature_dim // 2, num_classes),
        )

    def forward(self, embedding: torch.Tensor) -> torch.Tensor:
        return self.head(embedding)


class MRINetwork(nn.Module):
    """Complete 3D MRI Deep Learning Network combining MRIEncoder and MRIClassifier."""

    def __init__(
        self,
        in_channels: int = 1,
        feature_dim: int = 128,
        num_classes: int = 3,
        dropout: float = 0.2,
        encoder: Optional[MRIEncoder] = None,
        classifier: Optional[MRIClassifier] = None,
    ) -> None:
        super().__init__()
        self.encoder = encoder or MRIEncoder(in_channels=in_channels, feature_dim=feature_dim, dropout=dropout)
        self.classifier = classifier or MRIClassifier(feature_dim=feature_dim, num_classes=num_classes, dropout=dropout)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder.extract_features(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embedding = self.extract_features(x)
        logits = self.classifier(embedding)
        return logits
