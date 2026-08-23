"""Leak-free subject-level dataset partitioner for FedXAI."""

from typing import Tuple
import numpy as np
from torch.utils.data import Subset
from ml.data.base import BaseMultimodalDataset


def split_dataset_by_subject(
    dataset: BaseMultimodalDataset,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[Subset, Subset, Subset]:
    """Partition a BaseMultimodalDataset into train, validation, and test subsets strictly by Subject ID."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError(f"Split ratios must sum to 1.0 (got {train_ratio + val_ratio + test_ratio}).")

    all_subject_ids = dataset.get_subject_ids()
    unique_subjects = np.unique(all_subject_ids)
    num_unique = len(unique_subjects)

    rng = np.random.RandomState(seed)
    shuffled_subjects = unique_subjects.copy()
    rng.shuffle(shuffled_subjects)

    num_train = int(np.round(train_ratio * num_unique))
    num_val = int(np.round(val_ratio * num_unique))

    train_subjects = set(shuffled_subjects[:num_train])
    val_subjects = set(shuffled_subjects[num_train : num_train + num_val])
    test_subjects = set(shuffled_subjects[num_train + num_val :])

    assert len(train_subjects.intersection(val_subjects)) == 0, "Subject leakage detected between Train and Val splits!"
    assert len(train_subjects.intersection(test_subjects)) == 0, "Subject leakage detected between Train and Test splits!"
    assert len(val_subjects.intersection(test_subjects)) == 0, "Subject leakage detected between Val and Test splits!"

    train_indices = [i for i, sub_id in enumerate(all_subject_ids) if sub_id in train_subjects]
    val_indices = [i for i, sub_id in enumerate(all_subject_ids) if sub_id in val_subjects]
    test_indices = [i for i, sub_id in enumerate(all_subject_ids) if sub_id in test_subjects]

    return (
        Subset(dataset, train_indices),
        Subset(dataset, val_indices),
        Subset(dataset, test_indices),
    )
