"""Federated Coordinator orchestrating rounds, client communication, and FedAvg aggregation for FedXAI Phase 6."""

import copy
import os
from typing import Callable, Dict, List, Optional, Any
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ml.config import load_config
from ml.data import BaseMultimodalDataset, MockADNIDataset, create_dataloaders, split_dataset_by_subject
from ml.federated.aggregator import FedAvgAggregator
from ml.federated.client import FederatedClient
from ml.federated.partitioner import partition_dataset_for_clients
from ml.models import ClinicalNetwork, MRINetwork, MultimodalFusionModel
from ml.training import ClinicalTrainer, MRITrainer, MultimodalTrainer
from ml.utils.logger import setup_logger
from ml.utils.seed import set_seed


class FederatedCoordinator:
    """Orchestrator managing multi-client federated learning rounds, FedAvg aggregation, and global evaluation."""

    def __init__(
        self,
        num_clients: int = 3,
        clients_per_round: int = 3,
        num_rounds: int = 5,
        local_epochs: int = 2,
        learning_rate: float = 0.001,
        partition_strategy: str = "iid",
        model_type: str = "multimodal",
        min_fit_clients: int = 2,
        seed: int = 42,
        save_dir: str = "experiments",
        logger: Optional[object] = None,
        round_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancellation_token: Optional[Callable[[], bool]] = None,
    ) -> None:
        self.num_clients = num_clients
        self.clients_per_round = min(clients_per_round, num_clients)
        self.num_rounds = num_rounds
        self.local_epochs = local_epochs
        self.learning_rate = learning_rate
        self.partition_strategy = partition_strategy
        self.model_type = model_type
        self.min_fit_clients = min_fit_clients
        self.seed = seed
        self.save_dir = save_dir
        self.logger = logger or setup_logger("FederatedCoordinator")
        self.round_callback = round_callback
        self.cancellation_token = cancellation_token

        self.aggregator = FedAvgAggregator()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.best_global_f1 = -1.0

    def _instantiate_global_model(self, num_classes: int) -> nn.Module:
        """Instantiate template global neural network model."""
        config = load_config()
        if self.model_type == "multimodal":
            return MultimodalFusionModel(
                mri_in_channels=config.model.get("mri_encoder", {}).get("in_channels", 1),
                mri_feature_dim=config.model.get("mri_encoder", {}).get("feature_dim", 128),
                clinical_in_features=config.model.get("clinical_net", {}).get("in_features", 7),
                clinical_feature_dim=config.model.get("clinical_net", {}).get("feature_dim", 32),
                fusion_hidden_dims=config.model.get("fusion", {}).get("fusion_hidden_dims", [64, 32]),
                num_classes=num_classes,
            )
        elif self.model_type == "mri":
            return MRINetwork(
                in_channels=config.model.get("mri_encoder", {}).get("in_channels", 1),
                feature_dim=config.model.get("mri_encoder", {}).get("feature_dim", 128),
                num_classes=num_classes,
            )
        else:
            return ClinicalNetwork(
                in_features=config.model.get("clinical_net", {}).get("in_features", 7),
                feature_dim=config.model.get("clinical_net", {}).get("feature_dim", 32),
                num_classes=num_classes,
            )

    def run_federated_simulation(self) -> List[Dict[str, Any]]:
        """Execute full multi-round federated learning simulation."""
        set_seed(self.seed)
        config = load_config()

        self.logger.info("==================================================")
        self.logger.info("FedXAI Phase 6: Federated Learning Simulation")
        self.logger.info(f"Clients: {self.num_clients} | Rounds: {self.num_rounds} | Local Epochs: {self.local_epochs} | Strategy: {self.partition_strategy}")
        self.logger.info("==================================================")

        # 1. Dataset & Partition setup
        dataset_cfg = config.dataset
        mri_shape = tuple(dataset_cfg.get("mri", {}).get("image_shape", [1, 32, 32, 32]))
        num_classes = dataset_cfg.get("target", {}).get("num_classes", 3)

        dataset = MockADNIDataset(
            num_subjects=dataset_cfg.get("num_subjects", 60),
            visits_per_subject=dataset_cfg.get("visits_per_subject", ["m00", "m06", "m12"]),
            mri_shape=mri_shape,
            seed=self.seed,
        )

        train_ds, val_ds, _ = split_dataset_by_subject(
            dataset,
            train_ratio=dataset_cfg.get("train_split", 0.70),
            val_ratio=dataset_cfg.get("val_split", 0.15),
            test_ratio=dataset_cfg.get("test_split", 0.15),
            seed=self.seed,
        )

        # Global evaluation dataloader
        _, global_val_loader, _ = create_dataloaders(
            train_ds, val_ds, val_ds, batch_size=config.training.get("batch_size", 16)
        )

        # Partition training set across simulated healthcare clients
        client_partitions = partition_dataset_for_clients(
            train_ds.dataset if hasattr(train_ds, "dataset") else dataset,
            num_clients=self.num_clients,
            strategy=self.partition_strategy,
            batch_size=config.training.get("batch_size", 16),
            seed=self.seed,
        )

        # Create FederatedClient objects
        clients: Dict[str, FederatedClient] = {}
        for c_id, p_info in client_partitions.items():
            clients[c_id] = FederatedClient(
                client_id=c_id,
                client_name=str(p_info["client_name"]),
                dataloader=p_info["dataloader"],
                num_samples=int(p_info["num_samples"]),
                device=self.device,
                logger=self.logger,
            )

        # 2. Instantiate Global Model
        global_model = self._instantiate_global_model(num_classes)
        global_model.to(self.device)
        global_weights = copy.deepcopy(global_model.state_dict())

        checkpoints_dir = os.path.join(self.save_dir, "checkpoints")
        os.makedirs(checkpoints_dir, exist_ok=True)

        history: List[Dict[str, Any]] = []
        rng = np.random.RandomState(self.seed)

        # 3. Federated Round Execution Loop
        for fl_round in range(1, self.num_rounds + 1):
            if self.cancellation_token and self.cancellation_token():
                self.logger.info(f"[FL] Simulation cancelled prior to round {fl_round}.")
                break

            self.logger.info(f"\n[FL] Starting Federated Round {fl_round}/{self.num_rounds}")

            # Select clients for current round
            all_client_ids = list(clients.keys())
            selected_ids = rng.choice(all_client_ids, size=self.clients_per_round, replace=False).tolist()

            client_updates: List[Dict[str, Any]] = []

            # Execute local training across selected client nodes
            for c_id in selected_ids:
                client = clients[c_id]
                update = client.train_local(
                    global_state_dict=global_weights,
                    model_template=global_model,
                    local_epochs=self.local_epochs,
                    learning_rate=self.learning_rate,
                    model_type=self.model_type,
                )
                client_updates.append(update)

            # Filter successful client updates
            successful_updates = [up for up in client_updates if up.get("status") == "success"]

            if len(successful_updates) < self.min_fit_clients:
                self.logger.error(
                    f"[FL] Round {fl_round} failed: Only {len(successful_updates)} successful clients "
                    f"(Minimum required: {self.min_fit_clients}). Skipping aggregation."
                )
                continue

            # Aggregate client updates using FedAvg
            self.logger.info(f"[FL] Aggregating updates from {len(successful_updates)} clients using FedAvg...")
            global_weights = self.aggregator.aggregate(successful_updates)
            global_model.load_state_dict(global_weights)

            # Evaluate global model on global validation set
            if self.model_type == "multimodal":
                evaluator = MultimodalTrainer(
                    model=global_model,
                    train_loader=global_val_loader,
                    val_loader=global_val_loader,
                    device=self.device,
                    logger=self.logger,
                )
            elif self.model_type == "mri":
                evaluator = MRITrainer(
                    model=global_model,
                    train_loader=global_val_loader,
                    val_loader=global_val_loader,
                    device=self.device,
                    logger=self.logger,
                )
            else:
                evaluator = ClinicalTrainer(
                    model=global_model,
                    train_loader=global_val_loader,
                    val_loader=global_val_loader,
                    device=self.device,
                    logger=self.logger,
                )

            global_metrics = evaluator.validate()

            self.logger.info(
                f"[FL] Round {fl_round} Global Evaluation | "
                f"Loss: {global_metrics.get('val_loss', 0.0):.4f} | "
                f"Acc: {global_metrics.get('accuracy', 0.0):.4f} | "
                f"F1: {global_metrics.get('f1_score', 0.0):.4f} | "
                f"ROC-AUC: {global_metrics.get('roc_auc', 0.0):.4f}"
            )

            # Save Round Checkpoint
            checkpoint_path = os.path.join(checkpoints_dir, f"global_round_{fl_round:03d}.pt")
            latest_path = os.path.join(checkpoints_dir, "latest.pt")
            checkpoint_payload = {
                "round": fl_round,
                "global_state_dict": global_weights,
                "num_clients": self.num_clients,
                "global_metrics": global_metrics,
            }
            torch.save(checkpoint_payload, checkpoint_path)
            torch.save(checkpoint_payload, latest_path)

            if global_metrics.get("f1_score", 0.0) > self.best_global_f1:
                self.best_global_f1 = global_metrics.get("f1_score", 0.0)
                best_path = os.path.join(checkpoints_dir, "best.pt")
                torch.save(checkpoint_payload, best_path)

            # Record round information
            round_info = {
                "round": fl_round,
                "selected_clients": selected_ids,
                "client_updates": [
                    {
                        "client_id": up["client_id"],
                        "client_name": up["client_name"],
                        "num_samples": up["num_samples"],
                        "metrics": up["metrics"],
                        "status": up["status"],
                    }
                    for up in client_updates
                ],
                "global_metrics": global_metrics,
                "checkpoint_path": checkpoint_path,
            }
            history.append(round_info)

            if self.round_callback is not None:
                self.round_callback(round_info)

        return history
