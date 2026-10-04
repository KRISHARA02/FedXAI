"""Unit tests for gRPC Coordinator Server and Servicer in FedXAI Phase 9."""

import time
import unittest
import grpc
import torch

from ml.federated.transport.grpc_server import FederatedGRPCServer
from ml.federated.transport.proto import federated_pb2, federated_pb2_grpc
from ml.federated.transport.serialization import state_dict_to_proto

import secrets

from backend.core.config import settings

TOKEN = settings.CLIENT_TOKENS.setdefault("client_1", secrets.token_urlsafe(16))  # no built-in tokens: register one


class TestGRPCServer(unittest.TestCase):
    """Test suite for FederatedGRPCServer."""

    @classmethod
    def setUpClass(cls):
        cls.port = 50052
        cls.server = FederatedGRPCServer(host="127.0.0.1", port=cls.port)
        cls.server.start()
        time.sleep(0.5)

        cls.channel = grpc.insecure_channel(f"127.0.0.1:{cls.port}")
        cls.stub = federated_pb2_grpc.FederatedServiceStub(cls.channel)

    @classmethod
    def tearDownClass(cls):
        cls.channel.close()
        cls.server.stop(grace=0.5)

    def test_grpc_registration_and_model_download(self):
        """Verify client registration and global model download via gRPC."""
        # 1. Register Client
        reg_req = federated_pb2.RegisterRequest(
            client_id="client_1",
            client_name="Hospital A",
            num_samples=100,
            auth_token=TOKEN,
        )
        reg_res = self.stub.RegisterClient(reg_req)
        self.assertTrue(reg_res.success)
        self.assertTrue(reg_res.session_id.startswith("session_client_1_"))

        # Set Global Model Context
        sample_weights = {"weight": torch.tensor([1.0, 2.0])}
        self.server.servicer.set_round_context(
            round_num=1,
            total_rounds=5,
            global_weights=sample_weights,
        )

        # 2. Get Global Model
        get_req = federated_pb2.GetGlobalModelRequest(
            client_id="client_1",
            session_id=reg_res.session_id,
            round=1,
        )
        get_res = self.stub.GetGlobalModel(get_req)
        self.assertEqual(get_res.round, 1)
        self.assertEqual(len(get_res.tensors), 1)

    def test_grpc_unregistered_client_rejection(self):
        """Verify unregistered client calls are rejected with UNAUTHENTICATED."""
        reg_req = federated_pb2.RegisterRequest(
            client_id="client_bad",
            client_name="Hacker Node",
            num_samples=10,
            auth_token="bad_token",
        )
        with self.assertRaises(grpc.RpcError) as cm:
            self.stub.RegisterClient(reg_req)
        self.assertEqual(cm.exception.code(), grpc.StatusCode.UNAUTHENTICATED)


if __name__ == "__main__":
    unittest.main()
