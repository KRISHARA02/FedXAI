"""Federated gRPC Coordinator Server for FedXAI Phase 9."""

from concurrent import futures
import json
import logging
import threading
import time
from typing import Dict, List, Optional, Tuple, Any
import grpc
import torch

from backend.app.core.security import validate_client_credentials
from ml.federated.privacy import compute_privacy_budget
from ml.federated.transport.proto import federated_pb2, federated_pb2_grpc
from ml.federated.transport.serialization import proto_to_state_dict, state_dict_to_proto
from ml.federated.validation import validate_client_update
from ml.utils.logger import setup_logger
from ml.utils.security_logger import get_security_logger


class FederatedGRPCCoordinatorServicer(federated_pb2_grpc.FederatedServiceServicer):
    """gRPC Servicer handling networked federated client registration, global model sync, and update submissions."""

    def __init__(self, logger: Optional[logging.Logger] = None):
        self.logger = logger or setup_logger("gRPC_Coordinator")
        self.sec_logger = get_security_logger()
        self.lock = threading.Lock()

        # Connected client tracking
        self.registered_clients: Dict[str, Dict[str, Any]] = {}
        self.current_round = 1
        self.total_rounds = 5
        self.model_type = "multimodal"
        self.global_state_dict: Dict[str, torch.Tensor] = {}
        self.received_updates: Dict[str, Dict[str, Any]] = {}
        self.round_status = "WAITING"  # 'WAITING', 'TRAINING', 'AGGREGATING', 'COMPLETED'
        self.min_clients = 2

    def set_round_context(
        self,
        round_num: int,
        total_rounds: int,
        global_weights: Dict[str, torch.Tensor],
        model_type: str = "multimodal",
        min_clients: int = 2,
    ) -> None:
        """Set current round context for gRPC servicer."""
        with self.lock:
            self.current_round = round_num
            self.total_rounds = total_rounds
            self.global_state_dict = global_weights
            self.model_type = model_type
            self.min_clients = min_clients
            self.received_updates.clear()
            self.round_status = "TRAINING"

    def RegisterClient(self, request: federated_pb2.RegisterRequest, context: grpc.ServicerContext) -> federated_pb2.RegisterResponse:
        client_id = request.client_id
        auth_token = request.auth_token

        # 1. Authenticate client Bearer token
        if not validate_client_credentials(client_id, auth_token):
            self.sec_logger.warning(f"[SECURITY] [gRPC] Rejected unregistered client '{client_id}'.")
            context.abort(grpc.StatusCode.UNAUTHENTICATED, f"Invalid credentials for client '{client_id}'.")

        session_id = f"session_{client_id}_{int(time.time())}"

        with self.lock:
            self.registered_clients[client_id] = {
                "client_name": request.client_name,
                "num_samples": request.num_samples,
                "session_id": session_id,
                "last_seen": time.time(),
                "status": "REGISTERED",
            }

        self.sec_logger.info(f"[SECURITY] [gRPC] Client '{client_id}' ({request.client_name}) successfully registered.")
        return federated_pb2.RegisterResponse(
            success=True,
            message="Client registration accepted.",
            session_id=session_id,
        )

    def Heartbeat(self, request: federated_pb2.HeartbeatRequest, context: grpc.ServicerContext) -> federated_pb2.HeartbeatResponse:
        client_id = request.client_id
        with self.lock:
            if client_id in self.registered_clients:
                self.registered_clients[client_id]["last_seen"] = time.time()
                action = "TRAIN" if self.round_status == "TRAINING" else "WAIT"
                return federated_pb2.HeartbeatResponse(
                    status="ONLINE",
                    server_round=self.current_round,
                    action=action,
                )

        context.abort(grpc.StatusCode.UNAUTHENTICATED, f"Client '{client_id}' not registered.")

    def GetGlobalModel(self, request: federated_pb2.GetGlobalModelRequest, context: grpc.ServicerContext) -> federated_pb2.GetGlobalModelResponse:
        client_id = request.client_id
        with self.lock:
            if client_id not in self.registered_clients:
                context.abort(grpc.StatusCode.UNAUTHENTICATED, "Client not registered.")

            proto_tensors = state_dict_to_proto(self.global_state_dict)
            return federated_pb2.GetGlobalModelResponse(
                round=self.current_round,
                model_type=self.model_type,
                tensors=proto_tensors,
            )

    def SubmitModelUpdate(self, request: federated_pb2.SubmitModelUpdateRequest, context: grpc.ServicerContext) -> federated_pb2.SubmitModelUpdateResponse:
        client_id = request.client_id

        with self.lock:
            if client_id not in self.registered_clients:
                context.abort(grpc.StatusCode.UNAUTHENTICATED, "Client not registered.")

            if request.round != self.current_round:
                self.logger.warning(f"[gRPC] Client '{client_id}' submitted update for stale round {request.round} (Current: {self.current_round})")
                return federated_pb2.SubmitModelUpdateResponse(success=False, message="Stale round update rejected.")

            # Deserialize tensors
            client_weights = proto_to_state_dict(list(request.tensors))

            # Validate Model Update
            is_valid, err_msg = validate_client_update(client_id, client_weights, self.global_state_dict)
            if not is_valid:
                self.sec_logger.warning(f"[SECURITY] [gRPC] Client '{client_id}' update REJECTED: {err_msg}")
                return federated_pb2.SubmitModelUpdateResponse(success=False, message=f"Update validation failed: {err_msg}")

            metrics = json.loads(request.metrics_json) if request.metrics_json else {}
            privacy_meta = json.loads(request.privacy_meta_json) if request.privacy_meta_json else {}

            self.received_updates[client_id] = {
                "client_id": client_id,
                "client_name": self.registered_clients[client_id]["client_name"],
                "weights": client_weights,
                "num_samples": request.num_samples,
                "metrics": metrics,
                "privacy_meta": privacy_meta,
                "status": "success",
            }

            self.logger.info(f"[gRPC] Received valid model update from '{client_id}' for round {request.round}.")
            return federated_pb2.SubmitModelUpdateResponse(success=True, message="Update accepted.")

    def GetRoundStatus(self, request: federated_pb2.GetRoundStatusRequest, context: grpc.ServicerContext) -> federated_pb2.GetRoundStatusResponse:
        with self.lock:
            return federated_pb2.GetRoundStatusResponse(
                round=self.current_round,
                status=self.round_status,
                num_updates_received=len(self.received_updates),
            )


class FederatedGRPCServer:
    """gRPC Coordinator Server Manager handling lifecycle and listening socket."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 50051,
        ssl_enabled: bool = False,
        server_cert_path: Optional[str] = None,
        server_key_path: Optional[str] = None,
        logger: Optional[logging.Logger] = None,
    ):
        self.host = host
        self.port = port
        self.ssl_enabled = ssl_enabled
        self.server_cert_path = server_cert_path
        self.server_key_path = server_key_path
        self.logger = logger or setup_logger("gRPC_Server")
        self.servicer = FederatedGRPCCoordinatorServicer(logger=self.logger)
        self.server: Optional[grpc.Server] = None

    def start(self) -> None:
        """Start background gRPC server with optional TLS support."""
        import os
        self.server = grpc.server(futures.ThreadPoolExecutor(max_workers=10))
        federated_pb2_grpc.add_FederatedServiceServicer_to_server(self.servicer, self.server)
        bind_address = f"{self.host}:{self.port}"

        if (
            self.ssl_enabled
            and self.server_cert_path
            and self.server_key_path
            and os.path.exists(self.server_cert_path)
            and os.path.exists(self.server_key_path)
        ):
            with open(self.server_key_path, "rb") as kf:
                private_key = kf.read()
            with open(self.server_cert_path, "rb") as cf:
                certificate_chain = cf.read()
            credentials = grpc.ssl_server_credentials([(private_key, certificate_chain)])
            self.server.add_secure_port(bind_address, credentials)
            self.logger.info(f"gRPC Coordinator Server listening securely (TLS) on {bind_address}")
        else:
            self.server.add_insecure_port(bind_address)
            self.logger.info(f"gRPC Coordinator Server listening on {bind_address}")

        self.server.start()

    def stop(self, grace: float = 1.0) -> None:
        """Stop gRPC server."""
        if self.server:
            self.server.stop(grace=grace)
            self.logger.info("gRPC Coordinator Server stopped.")

