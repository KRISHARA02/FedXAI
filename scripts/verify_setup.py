"""FedXAI Entry Point & System Verifier.

Privacy-Preserving Multimodal Deep Learning for Alzheimer's Disease Diagnosis.
"""

import os
import sys

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app")))

from ml.config.config import load_config
from ml.data import MockADNIDataset, create_dataloaders, split_dataset_by_subject
from ml.models import ClinicalNetwork, MRINetwork
from ml.training import ClinicalTrainer, MRITrainer
from ml.utils.logger import setup_logger
from ml.utils.seed import set_seed


def main() -> int:
    """Initialize system, verify Data Pipeline, MRI Model, and Clinical Model."""
    try:
        config = load_config()
    except Exception as e:
        print(f"Error loading configuration: {e}", file=sys.stderr)
        return 1

    logger = setup_logger(
        name="FedXAI",
        log_level="INFO",
        log_file="logs/fedxai.log",
    )

    logger.info("==================================================")
    logger.info("Initializing FedXAI Framework (ML Package)")
    logger.info("==================================================")

    seed = config.seed
    set_seed(seed)
    logger.info(f"Random seed initialized: {seed}")

    dataset_cfg = config.dataset
    mri_shape = tuple(dataset_cfg.get("mri", {}).get("image_shape", [1, 32, 32, 32]))

    dataset = MockADNIDataset(
        num_subjects=dataset_cfg.get("num_subjects", 60),
        visits_per_subject=dataset_cfg.get("visits_per_subject", ["m00", "m06", "m12"]),
        mri_shape=mri_shape,
        seed=seed,
    )

    train_ds, val_ds, test_ds = split_dataset_by_subject(
        dataset,
        train_ratio=dataset_cfg.get("train_split", 0.70),
        val_ratio=dataset_cfg.get("val_split", 0.15),
        test_ratio=dataset_cfg.get("test_split", 0.15),
        seed=seed,
    )

    batch_size = config.training.get("batch_size", 16)
    train_loader, val_loader, test_loader = create_dataloaders(
        train_ds, val_ds, test_ds, batch_size=batch_size, shuffle_train=True
    )
    logger.info(f"Phase 1 Data Pipeline verified: Train samples={len(train_ds)}, Val samples={len(val_ds)}")

    mri_cfg = config.model.get("mri_encoder", {})
    mri_feature_dim = mri_cfg.get("feature_dim", 128)
    num_classes = dataset_cfg.get("target", {}).get("num_classes", 3)

    mri_model = MRINetwork(
        in_channels=mri_cfg.get("in_channels", 1),
        feature_dim=mri_feature_dim,
        num_classes=num_classes,
        dropout=mri_cfg.get("dropout", 0.2),
    )
    logger.info(f"Phase 2 MRI Model initialized (feature_dim={mri_feature_dim}, num_classes={num_classes})")

    clinical_cfg = config.model.get("clinical_net", {})
    clinical_in_features = clinical_cfg.get("in_features", 7)
    clinical_feature_dim = clinical_cfg.get("feature_dim", 32)

    clinical_model = ClinicalNetwork(
        in_features=clinical_in_features,
        hidden_dims=clinical_cfg.get("hidden_dims", [64, 32]),
        feature_dim=clinical_feature_dim,
        num_classes=num_classes,
        dropout=clinical_cfg.get("dropout", 0.1),
    )
    logger.info(f"Phase 3 Clinical Model initialized (in_features={clinical_in_features}, feature_dim={clinical_feature_dim})")

    batch = next(iter(train_loader))
    mri_tensor = batch["mri"]
    clinical_tensor = batch["clinical"]

    mri_features = mri_model.extract_features(mri_tensor)
    clinical_features = clinical_model.extract_features(clinical_tensor)

    logger.info("Multimodal Feature Embeddings Verified for Phase 4 Fusion:")
    logger.info(f"  - MRI Input Shape        : {mri_tensor.shape}")
    logger.info(f"  - MRI Feature Embedding  : {mri_features.shape}")
    logger.info(f"  - Clinical Input Shape   : {clinical_tensor.shape}")
    logger.info(f"  - Clinical Feature Embed : {clinical_features.shape}")

    logger.info("==================================================")
    logger.info("FedXAI ML Package integration verified successfully!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
