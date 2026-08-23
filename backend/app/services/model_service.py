"""Model service providing status abstractions over ML model modules."""

from typing import List
from backend.app.schemas.models import ModelDetail, ModelStatusResponse
from ml.config import load_config


class ModelService:
    """Service handling model status queries and metadata retrieval."""

    def get_model_statuses(self) -> ModelStatusResponse:
        """Fetch status and architecture specifications for all project models."""
        config = load_config()

        mri_cfg = config.model.get("mri_encoder", {})
        clinical_cfg = config.model.get("clinical_net", {})
        fusion_cfg = config.model.get("fusion", {})
        fl_cfg = config.federated_learning

        models = [
            ModelDetail(
                id="mri_encoder",
                name="3D Structural MRI Encoder",
                type="mri",
                status="ready",
                architecture=mri_cfg.get("architecture", "3d_cnn"),
                feature_dim=mri_cfg.get("feature_dim", 128),
                description="3D Convolutional Neural Network extracting spatial neurodegeneration feature embeddings from structural MRI volumes.",
            ),
            ModelDetail(
                id="clinical_net",
                name="Tabular Clinical & Cognitive Network",
                type="clinical",
                status="ready",
                architecture=clinical_cfg.get("architecture", "mlp"),
                feature_dim=clinical_cfg.get("feature_dim", 32),
                description="Multi-Layer Perceptron encoding longitudinal clinical test scores (MMSE, CDR-SB, ADAS-Cog 13) and demographics into feature embeddings.",
            ),
            ModelDetail(
                id="multimodal_fusion",
                name="Multimodal Feature Fusion Network",
                type="multimodal",
                status="ready",
                architecture=fusion_cfg.get("architecture", "concatenation"),
                feature_dim=mri_cfg.get("feature_dim", 128) + clinical_cfg.get("feature_dim", 32),
                description="Multimodal neural network fusing 3D MRI (128d) and Clinical (32d) embeddings into a joint 160d representation for Alzheimer's diagnosis.",
            ),
            ModelDetail(
                id="federated_learning",
                name="Federated Learning Orchestrator (FedAvg)",
                type="federated",
                status="ready",
                architecture=fl_cfg.get("algorithm", "fedavg"),
                feature_dim=mri_cfg.get("feature_dim", 128) + clinical_cfg.get("feature_dim", 32),
                description="Decentralized privacy-preserving simulation orchestrator aggregating client updates across distributed hospital nodes using FedAvg.",
            ),
        ]

        return ModelStatusResponse(models=models)
