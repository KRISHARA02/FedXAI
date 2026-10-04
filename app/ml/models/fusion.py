"""Centralized Multimodal Feature Fusion Model for FedXAI Phase 4."""

from typing import Dict, List, Optional, Tuple, Union
import torch
import torch.nn as nn

from ml.models.base import BaseMultimodalFusionModel
from ml.models.clinical_encoder import ClinicalEncoder
from ml.models.mri_encoder import MRIEncoder


class MultimodalFusionModel(BaseMultimodalFusionModel):
    """Centralized Multimodal Fusion Network combining 3D MRI and Tabular Clinical Encoders."""

    def __init__(
        self,
        mri_encoder: Optional[MRIEncoder] = None,
        clinical_encoder: Optional[ClinicalEncoder] = None,
        fusion_hidden_dims: Optional[List[int]] = None,
        num_classes: int = 3,
        dropout: float = 0.2,
        # Default sub-network hyperparams if encoders are not passed
        mri_in_channels: int = 1,
        mri_feature_dim: int = 128,
        clinical_in_features: int = 7,
        clinical_feature_dim: int = 32,
    ) -> None:
        super().__init__()

        # 1. Sub-network encoders (separately accessible for Phase 6 explainability)
        self.mri_encoder = mri_encoder or MRIEncoder(
            in_channels=mri_in_channels,
            feature_dim=mri_feature_dim,
            dropout=dropout,
        )
        self.clinical_encoder = clinical_encoder or ClinicalEncoder(
            in_features=clinical_in_features,
            feature_dim=clinical_feature_dim,
            dropout=dropout,
        )

        self.mri_feature_dim = self.mri_encoder.feature_dim
        self.clinical_feature_dim = self.clinical_encoder.feature_dim
        self.fused_dim = self.mri_feature_dim + self.clinical_feature_dim

        # 2. Configurable Fusion MLP
        hidden_dims = fusion_hidden_dims or [64, 32]
        fusion_layers: List[nn.Module] = []
        curr_dim = self.fused_dim

        for h_dim in hidden_dims:
            fusion_layers.append(nn.Linear(curr_dim, h_dim))
            fusion_layers.append(nn.BatchNorm1d(h_dim))
            fusion_layers.append(nn.LeakyReLU(negative_slope=0.1, inplace=True))
            fusion_layers.append(nn.Dropout(p=dropout))
            curr_dim = h_dim

        self.fusion_mlp = nn.Sequential(*fusion_layers)

        # 3. Classification Head
        self.classifier = nn.Linear(curr_dim, num_classes)

    def extract_mri_features(self, mri: torch.Tensor) -> torch.Tensor:
        """Extract spatial embedding vector from 3D MRI volume (128d)."""
        return self.mri_encoder.extract_features(mri)

    def extract_clinical_features(self, clinical: torch.Tensor) -> torch.Tensor:
        """Extract tabular feature embedding vector from clinical data (32d)."""
        return self.clinical_encoder.extract_features(clinical)

    def extract_features(
        self, mri: torch.Tensor, clinical: torch.Tensor
    ) -> torch.Tensor:
        """Extract concatenated multimodal feature vector (160d)."""
        mri_emb = self.extract_mri_features(mri)
        clinical_emb = self.extract_clinical_features(clinical)
        fused = torch.cat([mri_emb, clinical_emb], dim=1)
        return fused

    def forward(self, mri: torch.Tensor, clinical: torch.Tensor) -> torch.Tensor:
        """Forward pass outputting diagnostic class logits (Batch, num_classes)."""
        fused = self.extract_features(mri, clinical)
        fused_hidden = self.fusion_mlp(fused)
        logits = self.classifier(fused_hidden)
        return logits

    def predict(
        self, mri: torch.Tensor, clinical: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return class predictions and normalized class probabilities.

        Returns:
            Tuple of (preds, probs) where:
            - preds: (Batch,) predicted class indices
            - probs: (Batch, num_classes) softmax probabilities
        """
        logits = self.forward(mri, clinical)
        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)
        return preds, probs
