"""gRPC Transport Layer for FedXAI Phase 9 Real Distributed Federated Learning."""

from ml.federated.transport.grpc_client import FederatedGRPCClientNode
from ml.federated.transport.grpc_server import FederatedGRPCCoordinatorServicer, FederatedGRPCServer
from ml.federated.transport.serialization import proto_to_state_dict, state_dict_to_proto

__all__ = [
    "FederatedGRPCServer",
    "FederatedGRPCCoordinatorServicer",
    "FederatedGRPCClientNode",
    "state_dict_to_proto",
    "proto_to_state_dict",
]
