"""Unit tests for Differential Privacy (DP) Engine and Privacy Accountant in FedXAI Phase 8."""

import unittest
import torch

from ml.federated.privacy import apply_differential_privacy, compute_privacy_budget, compute_update_l2_norm


class TestDifferentialPrivacy(unittest.TestCase):
    """Test suite for Differential Privacy operations."""

    def test_l2_norm_clipping(self):
        """Verify update clipping caps the update L2 norm to max clip_norm threshold C."""
        g_weights = {"weight": torch.tensor([0.0, 0.0])}
        # Unclipped update has L2 norm = sqrt(3^2 + 4^2) = 5.0
        c_weights = {"weight": torch.tensor([3.0, 4.0])}

        clip_norm = 1.0
        protected, orig_norm, is_clipped = apply_differential_privacy(
            client_weights=c_weights,
            global_weights=g_weights,
            clip_norm=clip_norm,
            noise_multiplier=0.0,  # Disable noise to test clipping alone
            dp_enabled=True,
        )

        self.assertAlmostEqual(orig_norm, 5.0, places=4)
        self.assertTrue(is_clipped)

        delta = protected["weight"] - g_weights["weight"]
        clipped_norm = torch.norm(delta).item()
        self.assertAlmostEqual(clipped_norm, clip_norm, places=4)

    def test_gaussian_noise_addition(self):
        """Verify Gaussian noise addition modifies weights when DP is enabled."""
        g_weights = {"weight": torch.tensor([1.0, 1.0])}
        c_weights = {"weight": torch.tensor([1.0, 1.0])}

        protected_dp, _, _ = apply_differential_privacy(
            client_weights=c_weights,
            global_weights=g_weights,
            clip_norm=1.0,
            noise_multiplier=1.1,
            dp_enabled=True,
            seed=42,
        )

        protected_nodp, _, _ = apply_differential_privacy(
            client_weights=c_weights,
            global_weights=g_weights,
            clip_norm=1.0,
            noise_multiplier=1.1,
            dp_enabled=False,
        )

        self.assertFalse(torch.allclose(protected_dp["weight"], g_weights["weight"]))
        self.assertTrue(torch.allclose(protected_nodp["weight"], g_weights["weight"]))

    def test_privacy_accountant_calculation(self):
        """Verify privacy budget accountant returns valid finite epsilon and metadata."""
        budget = compute_privacy_budget(
            num_rounds=5,
            num_clients=3,
            clients_per_round=3,
            noise_multiplier=1.1,
            clip_norm=1.0,
            delta=1e-5,
            dp_enabled=True,
        )

        self.assertTrue(budget["dp_enabled"])
        self.assertIn("epsilon", budget)
        self.assertGreater(budget["epsilon"], 0.0)
        self.assertLess(budget["epsilon"], 50.0)


if __name__ == "__main__":
    unittest.main()
