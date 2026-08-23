"""Clinical Classification Head and Full End-to-End Clinical Network for FedXAI."""

from typing import Optional, List
import torch
import torch.nn as nn
from ml.models.clinical_encoder import ClinicalEncoder


class ClinicalClassifier(nn.Module):
    """Classification head mapping clinical feature embeddings to diagnostic class logits."""

    def __init__(self, feature_dim: int = 32, num_classes: int = 3, dropout: float = 0.1) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 2 if feature_dim > 16 else feature_dim),
            nn.BatchNorm1d(feature_dim // 2 if feature_dim > 16 else feature_dim),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(feature_dim // 2 if feature_dim > 16 else feature_dim, num_classes),
        )

    def forward(self, embedding: torch.Tensor) -> torch.Tensor:
        return self.head(embedding)


class ClinicalNetwork(nn.Module):
    """Complete Clinical/Cognitive Deep Learning Network combining ClinicalEncoder and ClinicalClassifier."""

    def __init__(
        self,
        in_features: int = 7,
        hidden_dims: Optional[List[int]] = None,
        feature_dim: int = 32,
        num_classes: int = 3,
        dropout: float = 0.1,
        encoder: Optional[ClinicalEncoder] = None,
        classifier: Optional[ClinicalClassifier] = None,
    ) -> None:
        super().__init__()
        self.encoder = encoder or ClinicalEncoder(
            in_features=in_features, hidden_dims=hidden_dims, feature_dim=feature_dim, dropout=dropout
        )
        self.classifier = classifier or ClinicalClassifier(feature_dim=feature_dim, num_classes=num_classes, dropout=dropout)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder.extract_features(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embedding = self.extract_features(x)
        logits = self.classifier(embedding)
        return logits
