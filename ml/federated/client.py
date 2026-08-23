"""Federated Client abstraction representing a local healthcare institution in FedXAI Phase 6."""

import copy
from typing import Any, Dict, Optional
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ml.models import ClinicalNetwork, MRINetwork, MultimodalFusionModel
from ml.training import ClinicalTrainer, MRITrainer, MultimodalTrainer
from ml.utils.logger import setup_logger


class FederatedClient:
    """Simulated Healthcare Client Node (Hospital) executing local training."""

    def __init__(
        self,
        client_id: str,
        client_name: str,
        dataloader: DataLoader,
        num_samples: int,
        device: str = "auto",
        logger: Optional[object] = None,
    ) -> None:
        self.client_id = client_id
        self.client_name = client_name
        self.dataloader = dataloader
        self.num_samples = num_samples
        self.device = device
        self.logger = logger or setup_logger(f"Client_{client_id}")

    def train_local(
        self,
        global_state_dict: Dict[str, torch.Tensor],
        model_template: nn.Module,
        local_epochs: int = 2,
        learning_rate: float = 0.001,
        model_type: str = "multimodal",
    ) -> Dict[str, Any]:
        """Load global model weights, execute local training on client partition, and return local weight update.

        Args:
            global_state_dict: Current global model parameter weights.
            model_template: Template neural network instance.
            local_epochs: Number of local SGD epochs.
            learning_rate: Local learning rate.
            model_type: Architecture type ('multimodal', 'mri', or 'clinical').

        Returns:
            Dict containing local state_dict weights, sample count, metrics, and execution status.
        """
        self.logger.info(f"[{self.client_name}] Local training started for {local_epochs} epochs ({self.num_samples} samples)...")

        try:
            # 1. Instantiate fresh local model instance and load global weights
            local_model = copy.deepcopy(model_template)
            local_model.load_state_dict(global_state_dict)

            optimizer = torch.optim.AdamW(local_model.parameters(), lr=learning_rate, weight_decay=1e-4)

            # 2. Instantiate local trainer engine
            if model_type == "multimodal":
                trainer = MultimodalTrainer(
                    model=local_model,
                    train_loader=self.dataloader,
                    val_loader=self.dataloader,
                    optimizer=optimizer,
                    device=self.device,
                    logger=self.logger,
                )
            elif model_type == "mri":
                trainer = MRITrainer(
                    model=local_model,
                    train_loader=self.dataloader,
                    val_loader=self.dataloader,
                    optimizer=optimizer,
                    device=self.device,
                    logger=self.logger,
                )
            else:
                trainer = ClinicalTrainer(
                    model=local_model,
                    train_loader=self.dataloader,
                    val_loader=self.dataloader,
                    optimizer=optimizer,
                    device=self.device,
                    logger=self.logger,
                )

            # 3. Fit local model for local_epochs
            history = trainer.fit(num_epochs=local_epochs)
            latest_metrics = history[-1] if history else {}

            self.logger.info(
                f"[{self.client_name}] Local training completed | "
                f"Train Loss: {latest_metrics.get('train_loss', 0.0):.4f} | "
                f"Val Acc: {latest_metrics.get('accuracy', 0.0):.4f} | "
                f"Val F1: {latest_metrics.get('f1', 0.0):.4f}"
            )

            return {
                "client_id": self.client_id,
                "client_name": self.client_name,
                "weights": local_model.state_dict(),
                "num_samples": self.num_samples,
                "metrics": {
                    "train_loss": float(latest_metrics.get("train_loss", 0.0)),
                    "val_loss": float(latest_metrics.get("val_loss", 0.0)),
                    "accuracy": float(latest_metrics.get("accuracy", 0.0)),
                    "precision": float(latest_metrics.get("precision", 0.0)),
                    "recall": float(latest_metrics.get("recall", 0.0)),
                    "f1": float(latest_metrics.get("f1", 0.0)),
                    "roc_auc": float(latest_metrics.get("roc_auc", 0.0)),
                },
                "status": "success",
            }

        except Exception as e:
            self.logger.error(f"[{self.client_name}] Local training failed: {e}", exc_info=True)
            return {
                "client_id": self.client_id,
                "client_name": self.client_name,
                "weights": None,
                "num_samples": self.num_samples,
                "metrics": {},
                "status": "failed",
                "error": str(e),
            }
