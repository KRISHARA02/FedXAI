"""Federated Learning Aggregator abstraction and FedAvg implementation for FedXAI Phase 6."""

from abc import ABC, abstractmethod
from typing import Dict, List, Any
import torch


class Aggregator(ABC):
    """Abstract base class for federated aggregation algorithms."""

    @abstractmethod
    def aggregate(self, client_updates: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        """Aggregate local client model updates into global model weights.

        Args:
            client_updates: List of client update dictionaries containing:
                - 'weights': Dict[str, torch.Tensor] (local model state_dict)
                - 'num_samples': int (number of local training samples)
                - 'status': str ('success' or 'failed')

        Returns:
            Dict[str, torch.Tensor]: Aggregated global model state_dict.
        """
        pass


class FedAvgAggregator(Aggregator):
    """Federated Averaging (FedAvg) Baseline Aggregator.

    Computes parameter-wise weighted average:
        W_global = sum_{k in S_t} (n_k / N) * W_k
    where n_k is client sample count and N is total sample count across successful clients.
    """

    def aggregate(self, client_updates: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        """Perform FedAvg parameter aggregation over successful client updates."""
        # Filter for successful updates
        successful_updates = [
            up for up in client_updates if up.get("status") == "success" and "weights" in up
        ]

        if not successful_updates:
            raise ValueError("FedAvg aggregation failed: No successful client updates provided.")

        total_samples = sum(up["num_samples"] for up in successful_updates)
        if total_samples <= 0:
            raise ValueError(f"FedAvg aggregation failed: Total sample count across clients is {total_samples}.")

        first_weights = successful_updates[0]["weights"]
        global_state_dict: Dict[str, torch.Tensor] = {}

        for key, first_tensor in first_weights.items():
            # For floating point weight and bias tensors, compute weighted average
            if first_tensor.is_floating_point():
                weighted_sum = torch.zeros_like(first_tensor)
                for up in successful_updates:
                    client_w = up["weights"][key]
                    weight_factor = up["num_samples"] / float(total_samples)
                    weighted_sum += client_w * weight_factor
                global_state_dict[key] = weighted_sum
            else:
                # Non-floating point buffers (e.g. num_batches_tracked) pass through from first client
                global_state_dict[key] = first_tensor.clone()

        return global_state_dict
