"""End-to-End integration test for Real Distributed gRPC Federated Simulation in Phase 9."""

import os
import unittest
import torch
from ml.explainability.multimodal_explainer import MultimodalXAIExplainer
from ml.federated.coordinator import FederatedCoordinator


class TestGRPCE2E(unittest.TestCase):
    """Integration test suite for Distributed gRPC Federated Simulation and Phase 7 XAI compatibility."""

    def test_grpc_distributed_fl_simulation_and_xai(self):
        """Run a 3-client, 2-round Distributed gRPC FL simulation and verify Phase 7 XAI compatibility."""
        save_dir = "experiments/test_grpc_e2e_sim"
        grpc_port = 50053

        coordinator = FederatedCoordinator(
            num_clients=3,
            clients_per_round=3,
            num_rounds=2,
            local_epochs=1,
            learning_rate=0.001,
            partition_strategy="iid",
            model_type="multimodal",
            dp_enabled=True,
            dp_clip_norm=1.0,
            dp_noise_multiplier=1.1,
            dp_delta=1e-5,
            fl_mode="distributed",
            grpc_host="127.0.0.1",
            grpc_port=grpc_port,
            seed=42,
            save_dir=save_dir,
        )

        history = coordinator.run_federated_simulation()

        self.assertEqual(len(history), 2)
        self.assertTrue(history[1]["privacy_accounting"]["dp_enabled"])
        self.assertGreater(history[1]["privacy_accounting"]["epsilon"], 0.0)

        # Checkpoint path
        ckpt_path = os.path.join(save_dir, "checkpoints", "global_round_002.pt")
        self.assertTrue(os.path.exists(ckpt_path))

        # Verify Phase 7 XAI Explainer seamlessly consumes gRPC-trained global checkpoint
        explainer = MultimodalXAIExplainer(checkpoint_path=ckpt_path)
        mri = torch.randn(1, 1, 32, 32, 32)
        clinical = torch.randn(1, 7)

        report = explainer.explain_sample(mri, clinical)
        self.assertIn("prediction", report)
        self.assertIn("imaging_explanation", report)
        self.assertIn("clinical_explanation", report)
        self.assertIn("multimodal_explanation", report)


if __name__ == "__main__":
    unittest.main()
