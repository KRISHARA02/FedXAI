"""Networked gRPC Federated Client Node Process for FedXAI Phase 9."""

import json
import logging
import time
from typing import Dict, Optional, Any, Tuple
import grpc
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ml.federated.client import FederatedClient
from ml.federated.transport.proto import federated_pb2, federated_pb2_grpc
from ml.federated.transport.serialization import proto_to_state_dict, state_dict_to_proto
from ml.utils.logger import setup_logger
from ml.utils.security_logger import get_security_logger


class FederatedGRPCClientNode:
    """Networked gRPC Client Node representing a remote hospital executing local training."""

    def __init__(
        self,
        client_id: str,
        client_name: str,
        dataloader: DataLoader,
        num_samples: int,
        server_address: str = "127.0.0.1:50051",
        auth_token: str = "",  # this hospital's token from CLIENT_TOKENS_JSON; none built in (SEC-04)
        ssl_enabled: bool = False,
        ca_cert_path: Optional[str] = None,
        device: str = "auto",
        logger: Optional[logging.Logger] = None,
    ):
        self.client_id = client_id
        self.client_name = client_name
        self.dataloader = dataloader
        self.num_samples = num_samples
        self.server_address = server_address
        self.auth_token = auth_token
        self.ssl_enabled = ssl_enabled
        self.ca_cert_path = ca_cert_path
        self.device = device
        self.logger = logger or setup_logger(f"gRPC_Client_{client_id}")
        self.sec_logger = get_security_logger()

        self.session_id: Optional[str] = None
        self.channel: Optional[grpc.Channel] = None
        self.stub: Optional[federated_pb2_grpc.FederatedServiceStub] = None

        # Underlying local PyTorch client engine
        self.local_engine = FederatedClient(
            client_id=client_id,
            client_name=client_name,
            dataloader=dataloader,
            num_samples=num_samples,
            device=device,
            logger=self.logger,
        )

    def connect(self) -> bool:
        """Establish gRPC connection and authenticate/register with Coordinator Server."""
        import os
        try:
            if self.ssl_enabled and self.ca_cert_path and os.path.exists(self.ca_cert_path):
                with open(self.ca_cert_path, "rb") as cf:
                    root_certs = cf.read()
                credentials = grpc.ssl_channel_credentials(root_certificates=root_certs)
                self.channel = grpc.secure_channel(self.server_address, credentials)
            else:
                self.channel = grpc.insecure_channel(self.server_address)

            self.stub = federated_pb2_grpc.FederatedServiceStub(self.channel)

            req = federated_pb2.RegisterRequest(
                client_id=self.client_id,
                client_name=self.client_name,
                num_samples=self.num_samples,
                auth_token=self.auth_token,
            )

            res = self.stub.RegisterClient(req)
            if res.success:
                self.session_id = res.session_id
                self.logger.info(f"[{self.client_name}] Registered with gRPC Coordinator. Session ID: {self.session_id}")
                return True
            else:
                self.logger.error(f"[{self.client_name}] gRPC Registration failed: {res.message}")
                return False
        except Exception as e:
            self.logger.error(f"[{self.client_name}] Failed to connect to gRPC server at {self.server_address}: {e}")
            return False


    def fetch_global_model(self, target_round: int) -> Tuple[Dict[str, torch.Tensor], str]:
        """Fetch and deserialize global model parameters for target_round from gRPC Coordinator."""
        req = federated_pb2.GetGlobalModelRequest(
            client_id=self.client_id,
            session_id=self.session_id or "",
            round=target_round,
        )
        res = self.stub.GetGlobalModel(req)
        global_state_dict = proto_to_state_dict(list(res.tensors))
        return global_state_dict, res.model_type

    def train_and_submit_update(
        self,
        target_round: int,
        model_template: nn.Module,
        local_epochs: int = 2,
        learning_rate: float = 0.001,
        model_type: str = "multimodal",
        dp_enabled: bool = False,
        dp_clip_norm: float = 1.0,
        dp_noise_multiplier: float = 1.1,
    ) -> bool:
        """Fetch global weights over gRPC, execute local training & DP, and submit serialized update via gRPC."""
        try:
            # 1. Fetch global model weights over gRPC
            global_state_dict, _ = self.fetch_global_model(target_round)

            # 2. Execute local PyTorch training & DP protection
            update_res = self.local_engine.train_local(
                global_state_dict=global_state_dict,
                model_template=model_template,
                local_epochs=local_epochs,
                learning_rate=learning_rate,
                model_type=model_type,
                dp_enabled=dp_enabled,
                dp_clip_norm=dp_clip_norm,
                dp_noise_multiplier=dp_noise_multiplier,
            )

            if update_res.get("status") != "success" or update_res.get("weights") is None:
                self.logger.error(f"[{self.client_name}] Local training failed: {update_res.get('error')}")
                return False

            # 3. Serialize protected update tensors to Protobuf
            proto_tensors = state_dict_to_proto(update_res["weights"])

            submit_req = federated_pb2.SubmitModelUpdateRequest(
                client_id=self.client_id,
                session_id=self.session_id or "",
                round=target_round,
                num_samples=self.num_samples,
                tensors=proto_tensors,
                metrics_json=json.dumps(update_res["metrics"]),
                privacy_meta_json=json.dumps(update_res.get("privacy_meta", {})),
            )

            # 4. Submit update over gRPC
            submit_res = self.stub.SubmitModelUpdate(submit_req)
            if submit_res.success:
                self.logger.info(f"[{self.client_name}] Successfully submitted model update for round {target_round} over gRPC.")
                return True
            else:
                self.logger.error(f"[{self.client_name}] gRPC SubmitModelUpdate rejected: {submit_res.message}")
                return False

        except Exception as e:
            self.logger.error(f"[{self.client_name}] Error during gRPC round execution: {e}", exc_info=True)
            return False

    def disconnect(self) -> None:
        """Close gRPC channel."""
        if self.channel:
            self.channel.close()
            self.logger.info(f"[{self.client_name}] gRPC Channel closed.")
