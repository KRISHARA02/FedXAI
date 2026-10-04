"""Fault tolerance and security resilience tests for FedXAI Phase 9 gRPC."""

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


class TestGRPCResilience(unittest.TestCase):
    """Test suite for gRPC invalid update rejection and round synchronization."""

    @classmethod
    def setUpClass(cls):
        cls.port = 50054
        cls.server = FederatedGRPCServer(host="127.0.0.1", port=cls.port)
        cls.server.start()
        time.sleep(0.5)

        cls.channel = grpc.insecure_channel(f"127.0.0.1:{cls.port}")
        cls.stub = federated_pb2_grpc.FederatedServiceStub(cls.channel)

    @classmethod
    def tearDownClass(cls):
        cls.channel.close()
        cls.server.stop(grace=0.5)

    def test_stale_round_update_rejection(self):
        """Verify client update for a stale round is rejected by the gRPC coordinator."""
        reg_req = federated_pb2.RegisterRequest(
            client_id="client_1",
            client_name="Hospital A",
            num_samples=50,
            auth_token=TOKEN,
        )
        reg_res = self.stub.RegisterClient(reg_req)

        self.server.servicer.set_round_context(
            round_num=2,  # Current round is 2
            total_rounds=5,
            global_weights={"weight": torch.tensor([1.0, 2.0])},
        )

        stale_update_req = federated_pb2.SubmitModelUpdateRequest(
            client_id="client_1",
            session_id=reg_res.session_id,
            round=1,  # Submitting stale round 1
            num_samples=50,
            tensors=state_dict_to_proto({"weight": torch.tensor([1.1, 2.1])}),
        )

        submit_res = self.stub.SubmitModelUpdate(stale_update_req)
        self.assertFalse(submit_res.success)
        self.assertIn("Stale round update rejected", submit_res.message)


if __name__ == "__main__":
    unittest.main()
