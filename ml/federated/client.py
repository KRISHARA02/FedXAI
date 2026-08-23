"""Federated Client abstraction representing a local healthcare institution in FedXAI Phase 8."""

import copy
from typing import Any, Dict, Optional
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ml.federated.privacy import apply_differential_privacy
from ml.models import ClinicalNetwork, MRINetwork, MultimodalFusionModel
from ml.training import ClinicalTrainer, MRITrainer, MultimodalTrainer
from ml.utils.logger import setup_logger
from ml.utils.security_logger import get_security_logger


class FederatedClient:
    """Simulated Healthcare Client Node (Hospital) executing local training with Differential Privacy."""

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
        self.sec_logger = get_security_logger()

    def train_local(
        self,
        global_state_dict: Dict[str, torch.Tensor],
        model_template: nn.Module,
        local_epochs: int = 2,
        learning_rate: float = 0.001,
        model_type: str = "multimodal",
        dp_enabled: bool = False,
        dp_clip_norm: float = 1.0,
        dp_noise_multiplier: float = 1.1,
    ) -> Dict[str, Any]:
        """Load global model weights, execute local training on client partition, apply DP protection, and return update.

        Args:
            global_state_dict: Current global model parameter weights.
            model_template: Template neural network instance.
            local_epochs: Number of local SGD epochs.
            learning_rate: Local learning rate.
            model_type: Architecture type ('multimodal', 'mri', or 'clinical').
            dp_enabled: Toggle Differential Privacy protection on/off.
            dp_clip_norm: L2 update clip threshold C.
            dp_noise_multiplier: Gaussian noise multiplier sigma.

        Returns:
            Dict containing local state_dict weights, sample count, metrics, DP metadata, and status.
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

            raw_weights = local_model.state_dict()

            # 4. Apply Differential Privacy L2 Update Clipping and Gaussian Noise Injection
            protected_weights, update_norm, is_clipped = apply_differential_privacy(
                client_weights=raw_weights,
                global_weights=global_state_dict,
                clip_norm=dp_clip_norm,
                noise_multiplier=dp_noise_multiplier,
                dp_enabled=dp_enabled,
            )

            if dp_enabled:
                self.sec_logger.info(
                    f"[PRIVACY] [{self.client_name}] Update protected via DP | "
                    f"Orig L2 Norm: {update_norm:.4f} | Clipped: {is_clipped} | Noise Multiplier: {dp_noise_multiplier}"
                )

            return {
                "client_id": self.client_id,
                "client_name": self.client_name,
                "weights": protected_weights,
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
                "privacy_meta": {
                    "update_l2_norm": round(update_norm, 4),
                    "is_clipped": is_clipped,
                    "dp_enabled": dp_enabled,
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
                "privacy_meta": {},
                "status": "failed",
                "error": str(e),
            }
