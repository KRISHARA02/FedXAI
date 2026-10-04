"""Client dataset partitioner for FedXAI Phase 6.

Partitions a BaseMultimodalDataset across multiple simulated healthcare clients/hospitals
deterministically by subject ID to prevent data leakage across clients.
"""

from typing import Dict, List, Optional, Union
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from ml.data.base import BaseMultimodalDataset


def partition_dataset_for_clients(
    dataset: BaseMultimodalDataset,
    num_clients: int = 3,
    client_ratios: Optional[List[float]] = None,
    strategy: str = "iid",
    batch_size: int = 16,
    seed: int = 42,
) -> Dict[str, Dict[str, Union[str, int, Subset, DataLoader]]]:
    """Partition a dataset across simulated healthcare institutions by subject ID.

    Args:
        dataset: BaseMultimodalDataset instance.
        num_clients: Total number of healthcare clients.
        client_ratios: Proportion of data allocated per client (must sum to 1.0).
        strategy: Data partition strategy ('iid' or 'non_iid').
        batch_size: Mini-batch size for client DataLoaders.
        seed: Random seed for deterministic partitioning.

    Returns:
        Dict mapping client_id (e.g. 'client_1') to client partition dictionary.
    """
    if client_ratios is None:
        if num_clients == 3:
            client_ratios = [0.60, 0.25, 0.15]
        else:
            client_ratios = [1.0 / num_clients] * num_clients

    if not np.isclose(sum(client_ratios), 1.0):
        raise ValueError(f"Client ratios must sum to 1.0 (got {sum(client_ratios)}).")

    if isinstance(dataset, Subset):  # e.g. the training split only
        all_subject_ids = dataset.dataset.get_subject_ids()[dataset.indices]
    else:
        all_subject_ids = dataset.get_subject_ids()
    unique_subjects = np.unique(all_subject_ids)
    num_unique = len(unique_subjects)

    rng = np.random.RandomState(seed)

    if strategy == "iid":
        shuffled_subjects = unique_subjects.copy()
        rng.shuffle(shuffled_subjects)
    elif strategy == "non_iid":
        # Group subjects by primary diagnosis label to simulate heterogeneous class distribution
        subject_labels = {}
        for idx in range(len(dataset)):
            sample = dataset[idx]
            sub_id = sample["subject_id"]
            if sub_id not in subject_labels:
                subject_labels[sub_id] = sample["label"].item() if isinstance(sample["label"], torch.Tensor) else sample["label"]

        # Sort unique subjects by label
        sorted_subjects = sorted(unique_subjects, key=lambda s: subject_labels.get(s, 0))
        shuffled_subjects = np.array(sorted_subjects)
    else:
        raise ValueError(f"Unsupported partition strategy: '{strategy}'. Choose 'iid' or 'non_iid'.")

    # Calculate subject counts per client
    counts = [int(np.round(r * num_unique)) for r in client_ratios]
    diff = num_unique - sum(counts)
    counts[0] += diff  # Adjust rounding leftover to first client

    hospital_names = [
        "Hospital A (Primary Medical Center)",
        "Hospital B (Regional Clinic)",
        "Hospital C (Community Healthcare)",
        "Hospital D (Specialized Care)",
        "Hospital E (Research Institute)",
    ]

    client_partitions = {}
    current_idx = 0

    for i in range(num_clients):
        client_id = f"client_{i+1}"
        client_name = hospital_names[i] if i < len(hospital_names) else f"Hospital Node {i+1}"

        sub_count = counts[i]
        client_subjs = set(shuffled_subjects[current_idx : current_idx + sub_count])
        current_idx += sub_count

        # Find sample indices belonging to this client's assigned subjects
        sample_indices = [
            idx for idx, sub_id in enumerate(all_subject_ids) if sub_id in client_subjs
        ]

        subset = Subset(dataset, sample_indices)
        dataloader = DataLoader(
            subset,
            batch_size=batch_size,
            shuffle=True,
            drop_last=(len(sample_indices) > batch_size),
        )

        client_partitions[client_id] = {
            "client_id": client_id,
            "client_name": client_name,
            "subset": subset,
            "dataloader": dataloader,
            "num_subjects": len(client_subjs),
            "num_samples": len(sample_indices),
        }

    return client_partitions
