"""FedXAI Federated Learning Package."""

from ml.federated.aggregator import Aggregator, FedAvgAggregator
from ml.federated.client import FederatedClient
from ml.federated.coordinator import FederatedCoordinator
from ml.federated.partitioner import partition_dataset_for_clients

__all__ = [
    "Aggregator",
    "FedAvgAggregator",
    "FederatedClient",
    "FederatedCoordinator",
    "partition_dataset_for_clients",
]
