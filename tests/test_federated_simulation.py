"""Integration test for 3-client, 2-round Federated Learning simulation."""

import os
import unittest
import torch
from ml.federated.coordinator import FederatedCoordinator


class TestFederatedSimulation(unittest.TestCase):
    """Integration test suite verifying full multi-round federated learning simulation."""

    def test_federated_simulation_run_and_checkpoints(self):
        """Run a 3-client, 2-round FL simulation and verify checkpoint & metrics generation."""
        save_dir = "experiments/test_fl_sim"

        coordinator = FederatedCoordinator(
            num_clients=3,
            clients_per_round=3,
            num_rounds=2,
            local_epochs=1,
            learning_rate=0.001,
            partition_strategy="iid",
            model_type="multimodal",
            seed=42,
            save_dir=save_dir,
        )

        history = coordinator.run_federated_simulation()

        self.assertEqual(len(history), 2)
        self.assertEqual(history[0]["round"], 1)
        self.assertEqual(history[1]["round"], 2)

        # Verify global metrics exist
        self.assertIn("accuracy", history[1]["global_metrics"])
        self.assertIn("f1_score", history[1]["global_metrics"])

        # Verify checkpoints created
        ckpt_1 = os.path.join(save_dir, "checkpoints", "global_round_001.pt")
        ckpt_2 = os.path.join(save_dir, "checkpoints", "global_round_002.pt")
        self.assertTrue(os.path.exists(ckpt_1))
        self.assertTrue(os.path.exists(ckpt_2))

        payload_1 = torch.load(ckpt_1, weights_only=False)
        payload_2 = torch.load(ckpt_2, weights_only=False)

        self.assertEqual(payload_1["round"], 1)
        self.assertEqual(payload_2["round"], 2)
        self.assertIn("global_state_dict", payload_2)


if __name__ == "__main__":
    unittest.main()
