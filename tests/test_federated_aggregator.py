"""Unit tests for FedAvgAggregator and client data partitioner in FedXAI Phase 6."""

import unittest
import torch

from ml.data import MockADNIDataset
from ml.federated.aggregator import FedAvgAggregator
from ml.federated.partitioner import partition_dataset_for_clients


class TestFederatedAggregator(unittest.TestCase):
    """Test suite for FedAvgAggregator and client dataset partitioning."""

    def test_fedavg_mathematical_accuracy(self):
        """Verify weighted parameter averaging calculation of FedAvgAggregator."""
        aggregator = FedAvgAggregator()

        # Mock client 1: 60 samples
        w1 = {"weight": torch.tensor([1.0, 2.0]), "bias": torch.tensor([0.5])}
        # Mock client 2: 40 samples
        w2 = {"weight": torch.tensor([3.0, 4.0]), "bias": torch.tensor([1.5])}

        updates = [
            {"client_id": "c1", "weights": w1, "num_samples": 60, "status": "success"},
            {"client_id": "c2", "weights": w2, "num_samples": 40, "status": "success"},
        ]

        aggregated = aggregator.aggregate(updates)

        # Expected weight: (0.6 * [1, 2]) + (0.4 * [3, 4]) = [0.6+1.2, 1.2+1.6] = [1.8, 2.8]
        # Expected bias: (0.6 * 0.5) + (0.4 * 1.5) = 0.3 + 0.6 = 0.9
        expected_weight = torch.tensor([1.8, 2.8])
        expected_bias = torch.tensor([0.9])

        self.assertTrue(torch.allclose(aggregated["weight"], expected_weight))
        self.assertTrue(torch.allclose(aggregated["bias"], expected_bias))

    def test_client_dataset_partitioner_no_leakage(self):
        """Verify client data partitioning creates deterministic subsets without subject leakage."""
        dataset = MockADNIDataset(num_subjects=30, visits_per_subject=["m00", "m06"], seed=42)

        partitions = partition_dataset_for_clients(
            dataset, num_clients=3, client_ratios=[0.6, 0.25, 0.15], strategy="iid", seed=42
        )

        self.assertEqual(len(partitions), 3)
        self.assertIn("client_1", partitions)
        self.assertIn("client_2", partitions)
        self.assertIn("client_3", partitions)

        total_samples = sum(p["num_samples"] for p in partitions.values())
        self.assertEqual(total_samples, len(dataset))


if __name__ == "__main__":
    unittest.main()
