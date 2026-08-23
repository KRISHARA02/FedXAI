"""Unit tests for model update validation and sanity checking in FedXAI Phase 8."""

import unittest
import torch

from ml.federated.validation import validate_client_update


class TestModelUpdateValidation(unittest.TestCase):
    """Test suite for validate_client_update."""

    def setUp(self):
        self.global_weights = {
            "weight": torch.tensor([1.0, 2.0]),
            "bias": torch.tensor([0.5]),
        }

    def test_valid_update_acceptance(self):
        """Verify valid client state_dict update passes validation."""
        valid_update = {
            "weight": torch.tensor([1.1, 2.1]),
            "bias": torch.tensor([0.6]),
        }
        is_valid, err = validate_client_update("c1", valid_update, self.global_weights)
        self.assertTrue(is_valid)
        self.assertIsNone(err)

    def test_nan_and_inf_rejection(self):
        """Verify updates containing NaN or Infinity values are rejected."""
        nan_update = {
            "weight": torch.tensor([float("nan"), 2.0]),
            "bias": torch.tensor([0.5]),
        }
        is_valid, err = validate_client_update("c1", nan_update, self.global_weights)
        self.assertFalse(is_valid)
        self.assertIn("contains NaN values", err)

        inf_update = {
            "weight": torch.tensor([1.0, float("inf")]),
            "bias": torch.tensor([0.5]),
        }
        is_valid_inf, err_inf = validate_client_update("c1", inf_update, self.global_weights)
        self.assertFalse(is_valid_inf)
        self.assertIn("contains Infinite values", err_inf)

    def test_shape_mismatch_rejection(self):
        """Verify updates with mismatched tensor shapes are rejected."""
        mismatched_update = {
            "weight": torch.tensor([1.0, 2.0, 3.0]),
            "bias": torch.tensor([0.5]),
        }
        is_valid, err = validate_client_update("c1", mismatched_update, self.global_weights)
        self.assertFalse(is_valid)
        self.assertIn("shape mismatch", err)


if __name__ == "__main__":
    unittest.main()
