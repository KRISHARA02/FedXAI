"""PyTorch DataLoader factory functions for FedXAI."""

from typing import Tuple
from torch.utils.data import DataLoader, Dataset


def create_dataloaders(
    train_dataset: Dataset,
    val_dataset: Dataset,
    test_dataset: Dataset,
    batch_size: int = 16,
    num_workers: int = 0,
    shuffle_train: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create training, validation, and testing PyTorch DataLoaders.

    Args:
        train_dataset: PyTorch Dataset or Subset for training split.
        val_dataset: PyTorch Dataset or Subset for validation split.
        test_dataset: PyTorch Dataset or Subset for testing split.
        batch_size: Mini-batch size.
        num_workers: Number of subprocesses for data loading.
        shuffle_train: Whether to shuffle training batches.

    Returns:
        Tuple of (train_loader, val_loader, test_loader).
    """
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle_train,
        num_workers=num_workers,
        drop_last=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
    )

    return train_loader, val_loader, test_loader
