"""Unit tests for PyTorch State Dict Tensor Serialization over gRPC in FedXAI Phase 9."""

import unittest
import numpy as np
import torch

from ml.federated.transport.serialization import proto_to_state_dict, state_dict_to_proto


class TestGRPCSerialization(unittest.TestCase):
    """Test suite for TensorProto serialization and deserialization."""

    def test_state_dict_serialization_roundtrip(self):
        """Verify state_dict serialization to TensorProto and deserialization yields identical tensors."""
        original_state_dict = {
            "mri_encoder.conv1.weight": torch.randn(16, 1, 3, 3, 3),
            "mri_encoder.conv1.bias": torch.randn(16),
            "clinical_net.fc1.weight": torch.randn(64, 7),
            "step_count": torch.tensor(42, dtype=torch.int64),
        }

        proto_tensors = state_dict_to_proto(original_state_dict)
        self.assertEqual(len(proto_tensors), 4)

        reconstructed_state_dict = proto_to_state_dict(proto_tensors)
        self.assertEqual(set(original_state_dict.keys()), set(reconstructed_state_dict.keys()))

        for name, orig_tensor in original_state_dict.items():
            recon_tensor = reconstructed_state_dict[name]
            self.assertEqual(orig_tensor.shape, recon_tensor.shape)
            self.assertEqual(orig_tensor.dtype, recon_tensor.dtype)
            self.assertTrue(torch.allclose(orig_tensor.float(), recon_tensor.float(), atol=1e-5))


if __name__ == "__main__":
    unittest.main()
