"""Federated Coordinator supporting both Simulated (In-Process) and Distributed (gRPC) execution modes for FedXAI Phase 9."""

import copy
import secrets
import os
import threading
import time
from typing import Callable, Dict, List, Optional, Any
import numpy as np
import torch
import torch.nn as nn

from ml.config import load_config
from ml.data import MockADNIDataset, create_dataloaders, split_dataset_by_subject
from ml.federated.aggregator import FedAvgAggregator
from ml.federated.client import FederatedClient
from ml.federated.partitioner import partition_dataset_for_clients
from ml.federated.privacy import compute_privacy_budget
from ml.federated.transport import FederatedGRPCClientNode, FederatedGRPCServer
from ml.federated.validation import validate_client_update
from ml.models import ClinicalNetwork, MRINetwork, MultimodalFusionModel
from ml.training import ClinicalTrainer, MRITrainer, MultimodalTrainer
from ml.utils.logger import setup_logger
from ml.utils.security_logger import get_security_logger
from ml.utils.seed import set_seed


class FederatedCoordinator:
    """Orchestrator managing privacy-preserving multi-client federated learning rounds with FedAvg aggregation."""

    def __init__(
        self,
        num_clients: int = 3,
        clients_per_round: int = 3,
        num_rounds: int = 5,
        local_epochs: int = 2,
        learning_rate: float = 0.001,
        partition_strategy: str = "iid",
        model_type: str = "multimodal",
        dp_enabled: bool = False,
        dp_clip_norm: float = 1.0,
        dp_noise_multiplier: float = 1.1,
        dp_delta: float = 1e-5,
        min_fit_clients: int = 2,
        fl_mode: str = "simulated",  # 'simulated' or 'distributed' (gRPC)
        grpc_host: str = "127.0.0.1",
        grpc_port: int = 50051,
        seed: int = 42,
        save_dir: str = "experiments",
        dataset: Optional[Any] = None,
        dataset_path: Optional[str] = None,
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
        self.dp_enabled = dp_enabled
        self.dataset = dataset
        self.dataset_path = dataset_path
        self.dp_clip_norm = dp_clip_norm
        self.dp_noise_multiplier = dp_noise_multiplier
        self.dp_delta = dp_delta
        self.min_fit_clients = min_fit_clients
        self.fl_mode = fl_mode
        self.grpc_host = grpc_host
        self.grpc_port = grpc_port
        self.seed = seed
        self.save_dir = save_dir
        self.logger = logger or setup_logger("FederatedCoordinator")
        self.sec_logger = get_security_logger()
        self.round_callback = round_callback
        self.cancellation_token = cancellation_token

        self.aggregator = FedAvgAggregator()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.best_global_f1 = -1.0

        self.grpc_server: Optional[FederatedGRPCServer] = None

    def _instantiate_global_model(self, num_classes: int, in_features: Optional[int] = None) -> nn.Module:
        """Instantiate template global neural network model."""
        config = load_config()
        in_features = in_features or config.model.get("clinical_net", {}).get("in_features", 7)
        if self.model_type == "multimodal":
            return MultimodalFusionModel(
                mri_in_channels=config.model.get("mri_encoder", {}).get("in_channels", 1),
                mri_feature_dim=config.model.get("mri_encoder", {}).get("feature_dim", 128),
                clinical_in_features=in_features,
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
                in_features=in_features,
                feature_dim=config.model.get("clinical_net", {}).get("feature_dim", 32),
                num_classes=num_classes,
            )

    def run_federated_simulation(self) -> List[Dict[str, Any]]:
        """Execute multi-round federated learning in either Simulated or Distributed (gRPC) mode."""
        set_seed(self.seed)
        config = load_config()

        # Privacy Budget Accounting
        privacy_accountant = compute_privacy_budget(
            num_rounds=self.num_rounds,
            num_clients=self.num_clients,
            clients_per_round=self.clients_per_round,
            noise_multiplier=self.dp_noise_multiplier,
            clip_norm=self.dp_clip_norm,
            delta=self.dp_delta,
            dp_enabled=self.dp_enabled,
        )

        self.logger.info("==================================================")
        self.logger.info(f"FedXAI Phase 9: Real Distributed Federated Learning ({self.fl_mode.upper()} Mode)")
        self.logger.info(f"Clients: {self.num_clients} | Rounds: {self.num_rounds} | DP Enabled: {self.dp_enabled}")
        if self.fl_mode == "distributed":
            self.logger.info(f"gRPC Server Target: {self.grpc_host}:{self.grpc_port}")
        self.logger.info(f"Privacy Budget: Epsilon (eps) = {privacy_accountant['epsilon']}, Delta (delta) = {self.dp_delta}")
        self.logger.info("==================================================")

        dataset_cfg = config.dataset
        mri_shape = tuple(dataset_cfg.get("mri", {}).get("image_shape", [1, 32, 32, 32]))
        num_classes = dataset_cfg.get("target", {}).get("num_classes", 3)

        if self.dataset is not None:
            dataset = self.dataset
        elif self.dataset_path and os.path.exists(self.dataset_path):
            from ml.data.real_adni_dataset import RealADNIDataset
            dataset = RealADNIDataset(
                csv_path=self.dataset_path,
                subject_col="subject_id",
                visit_col="visit_code",
                label_col="diagnosis_code",
            )
        else:
            dataset = MockADNIDataset(
                num_subjects=dataset_cfg.get("num_subjects", 60),
                visits_per_subject=dataset_cfg.get("visits_per_subject", ["m00", "m06", "m12"]),
                mri_shape=mri_shape,
                seed=self.seed,
            )

        train_ds, val_ds, test_ds = split_dataset_by_subject(
            dataset,
            train_ratio=dataset_cfg.get("train_split", 0.70),
            val_ratio=dataset_cfg.get("val_split", 0.15),
            test_ratio=dataset_cfg.get("test_split", 0.15),
            seed=self.seed,
        )

        _, global_val_loader, global_test_loader = create_dataloaders(
            train_ds, val_ds, test_ds, batch_size=config.training.get("batch_size", 16)
        )

        # Clients get the training subjects only; val/test subjects stay unseen.
        client_partitions = partition_dataset_for_clients(
            train_ds,
            num_clients=self.num_clients,
            strategy=self.partition_strategy,
            batch_size=config.training.get("batch_size", 16),
            seed=self.seed,
        )

        global_model = self._instantiate_global_model(num_classes, in_features=int(dataset[0]["clinical"].shape[0]))
        global_model.to(self.device)
        global_weights = copy.deepcopy(global_model.state_dict())

        checkpoints_dir = os.path.join(self.save_dir, "checkpoints")
        os.makedirs(checkpoints_dir, exist_ok=True)

        history: List[Dict[str, Any]] = []

        if self.fl_mode == "distributed":
            # Phase 9: Distributed gRPC Execution
            self.grpc_server = FederatedGRPCServer(host=self.grpc_host, port=self.grpc_port, logger=self.logger)
            self.grpc_server.start()

            # Instantiate gRPC Client Nodes
            # Server and clients share this process: give each simulated hospital a fresh random token
            # for this run only, registered where the server checks it (no fixed tokens, SEC-04).
            from backend.core.config import settings as node_settings
            grpc_clients: Dict[str, FederatedGRPCClientNode] = {}
            for c_id, p_info in client_partitions.items():
                token = node_settings.CLIENT_TOKENS.setdefault(c_id, secrets.token_urlsafe(32))
                c_node = FederatedGRPCClientNode(
                    client_id=c_id,
                    client_name=str(p_info["client_name"]),
                    dataloader=p_info["dataloader"],
                    num_samples=int(p_info["num_samples"]),
                    server_address=f"{self.grpc_host}:{self.grpc_port}",
                    auth_token=token,
                    device=self.device,
                    logger=self.logger,
                )
                if c_node.connect():
                    grpc_clients[c_id] = c_node

            for fl_round in range(1, self.num_rounds + 1):
                if self.cancellation_token and self.cancellation_token():
                    self.logger.info(f"[FL] Simulation cancelled prior to round {fl_round}.")
                    break

                self.logger.info(f"\n[FL] [gRPC Network] Starting Distributed Round {fl_round}/{self.num_rounds}")
                self.grpc_server.servicer.set_round_context(
                    round_num=fl_round,
                    total_rounds=self.num_rounds,
                    global_weights=global_weights,
                    model_type=self.model_type,
                    min_clients=self.min_fit_clients,
                )

                # Multithreaded gRPC Client round execution
                threads = []
                for c_id, client_node in grpc_clients.items():
                    t = threading.Thread(
                        target=client_node.train_and_submit_update,
                        kwargs={
                            "target_round": fl_round,
                            "model_template": global_model,
                            "local_epochs": self.local_epochs,
                            "learning_rate": self.learning_rate,
                            "model_type": self.model_type,
                            "dp_enabled": self.dp_enabled,
                            "dp_clip_norm": self.dp_clip_norm,
                            "dp_noise_multiplier": self.dp_noise_multiplier,
                        },
                        daemon=True,
                    )
                    threads.append(t)
                    t.start()

                for t in threads:
                    t.join(timeout=30.0)

                servicer_updates = list(self.grpc_server.servicer.received_updates.values())
                valid_updates = [up for up in servicer_updates if up.get("status") == "success" and "weights" in up]

                if len(valid_updates) < self.min_fit_clients:
                    self.logger.error(f"[FL] gRPC Round {fl_round} failed: Insufficient valid client updates ({len(valid_updates)}).")
                    continue

                # FedAvg Aggregation over gRPC updates
                self.logger.info(f"[FL] Aggregating {len(valid_updates)} gRPC network updates using FedAvg...")
                global_weights = self.aggregator.aggregate(valid_updates)
                global_model.load_state_dict(global_weights)

                # Global Model Evaluation
                if self.model_type == "clinical":
                    evaluator = ClinicalTrainer(
                        model=global_model,
                        train_loader=global_val_loader,
                        val_loader=global_val_loader,
                        device=self.device,
                        logger=self.logger,
                    )
                else:
                    evaluator = MultimodalTrainer(
                        model=global_model,
                        train_loader=global_val_loader,
                        val_loader=global_val_loader,
                        device=self.device,
                        logger=self.logger,
                    )
                global_metrics = evaluator.validate()

                # Save Checkpoint
                checkpoint_path = os.path.join(checkpoints_dir, f"global_round_{fl_round:03d}.pt")
                latest_path = os.path.join(checkpoints_dir, "latest.pt")
                checkpoint_payload = {
                    "round": fl_round,
                    "global_state_dict": global_weights,
                    "num_clients": self.num_clients,
                    "global_metrics": global_metrics,
                    "privacy_accountant": privacy_accountant,
                    "fl_mode": "distributed_grpc",
                }
                torch.save(checkpoint_payload, checkpoint_path)
                torch.save(checkpoint_payload, latest_path)

                if global_metrics.get("f1_score", 0.0) > self.best_global_f1:
                    self.best_global_f1 = global_metrics.get("f1_score", 0.0)
                    torch.save(checkpoint_payload, os.path.join(checkpoints_dir, "best.pt"))

                round_info = {
                    "round": fl_round,
                    "selected_clients": list(grpc_clients.keys()),
                    "client_updates": [
                        {
                            "client_id": up["client_id"],
                            "client_name": up["client_name"],
                            "num_samples": up["num_samples"],
                            "metrics": up["metrics"],
                            "privacy_meta": up.get("privacy_meta", {}),
                            "status": up["status"],
                        }
                        for up in servicer_updates
                    ],
                    "global_metrics": global_metrics,
                    "privacy_accounting": privacy_accountant,
                    "checkpoint_path": checkpoint_path,
                }
                history.append(round_info)

                if self.round_callback is not None:
                    self.round_callback(round_info)

            # Disconnect gRPC clients & stop server
            for c_node in grpc_clients.values():
                c_node.disconnect()
            self.grpc_server.stop()

        else:
            # Legacy In-Process Simulation Mode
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

            rng = np.random.RandomState(self.seed)

            for fl_round in range(1, self.num_rounds + 1):
                if self.cancellation_token and self.cancellation_token():
                    break

                all_client_ids = list(clients.keys())
                selected_ids = rng.choice(all_client_ids, size=self.clients_per_round, replace=False).tolist()

                raw_updates: List[Dict[str, Any]] = []
                for c_id in selected_ids:
                    client = clients[c_id]
                    update = client.train_local(
                        global_state_dict=global_weights,
                        model_template=global_model,
                        local_epochs=self.local_epochs,
                        learning_rate=self.learning_rate,
                        model_type=self.model_type,
                        dp_enabled=self.dp_enabled,
                        dp_clip_norm=self.dp_clip_norm,
                        dp_noise_multiplier=self.dp_noise_multiplier,
                    )
                    raw_updates.append(update)

                valid_updates: List[Dict[str, Any]] = []
                for up in raw_updates:
                    if up.get("status") == "success" and "weights" in up:
                        is_valid, err_msg = validate_client_update(up["client_id"], up["weights"], global_weights)
                        if is_valid:
                            valid_updates.append(up)

                if len(valid_updates) < self.min_fit_clients:
                    continue

                global_weights = self.aggregator.aggregate(valid_updates)
                global_model.load_state_dict(global_weights)

                if self.model_type == "clinical":
                    evaluator = ClinicalTrainer(
                        model=global_model,
                        train_loader=global_val_loader,
                        val_loader=global_val_loader,
                        device=self.device,
                        logger=self.logger,
                    )
                else:
                    evaluator = MultimodalTrainer(
                        model=global_model,
                        train_loader=global_val_loader,
                        val_loader=global_val_loader,
                        device=self.device,
                        logger=self.logger,
                    )
                global_metrics = evaluator.validate()

                checkpoint_path = os.path.join(checkpoints_dir, f"global_round_{fl_round:03d}.pt")
                latest_path = os.path.join(checkpoints_dir, "latest.pt")
                checkpoint_payload = {
                    "round": fl_round,
                    "global_state_dict": global_weights,
                    "num_clients": self.num_clients,
                    "global_metrics": global_metrics,
                    "privacy_accountant": privacy_accountant,
                    "fl_mode": "simulated",
                }
                torch.save(checkpoint_payload, checkpoint_path)
                torch.save(checkpoint_payload, latest_path)

                if global_metrics.get("f1_score", 0.0) > self.best_global_f1:
                    self.best_global_f1 = global_metrics.get("f1_score", 0.0)
                    torch.save(checkpoint_payload, os.path.join(checkpoints_dir, "best.pt"))

                round_info = {
                    "round": fl_round,
                    "selected_clients": selected_ids,
                    "client_updates": [
                        {
                            "client_id": up["client_id"],
                            "client_name": up["client_name"],
                            "num_samples": up["num_samples"],
                            "metrics": up["metrics"],
                            "privacy_meta": up.get("privacy_meta", {}),
                            "status": up["status"],
                        }
                        for up in raw_updates
                    ],
                    "global_metrics": global_metrics,
                    "privacy_accounting": privacy_accountant,
                    "checkpoint_path": checkpoint_path,
                }
                history.append(round_info)

                if self.round_callback is not None:
                    self.round_callback(round_info)

        trainer_cls = ClinicalTrainer if self.model_type == "clinical" else MultimodalTrainer
        self.test_metrics = trainer_cls(
            model=global_model, train_loader=global_test_loader, val_loader=global_test_loader,
            device=self.device, logger=self.logger,
        ).validate()
        return history
