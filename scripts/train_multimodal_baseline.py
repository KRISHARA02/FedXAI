"""Baseline comparison experiment training MRI-only, Clinical-only, and Multimodal Fusion models on mock dataset for FedXAI Phase 4."""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app")))

import torch
from ml.config.config import load_config
from ml.data import MockADNIDataset, create_dataloaders, split_dataset_by_subject
from ml.models import ClinicalNetwork, MRINetwork, MultimodalFusionModel
from ml.training import ClinicalTrainer, MRITrainer, MultimodalTrainer
from ml.utils.logger import setup_logger
from ml.utils.seed import set_seed


def run_experiment() -> None:
    """Execute baseline comparison across MRI-only, Clinical-only, and Multimodal Fusion models."""
    config = load_config()
    logger = setup_logger(
        "MultimodalComparisonExperiment",
        log_file="logs/multimodal_baseline_experiment.log",
    )

    logger.info("==================================================")
    logger.info("FedXAI Phase 4: Multimodal Feature Fusion Experiment")
    logger.info("==================================================")

    seed = config.seed
    set_seed(seed)
    logger.info(f"Random seed initialized: {seed}")

    dataset_cfg = config.dataset
    mri_shape = tuple(dataset_cfg.get("mri", {}).get("image_shape", [1, 32, 32, 32]))

    # Load dataset with seed 42
    dataset = MockADNIDataset(
        num_subjects=dataset_cfg.get("num_subjects", 60),
        visits_per_subject=dataset_cfg.get("visits_per_subject", ["m00", "m06", "m12"]),
        mri_shape=mri_shape,
        seed=seed,
    )

    # Identical dataset partition across all experiments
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

    num_classes = dataset_cfg.get("target", {}).get("num_classes", 3)
    epochs = 5

    # --------------------------------------------------
    # Experiment A: MRI-only Model
    # --------------------------------------------------
    logger.info("\n--- Running Experiment A: MRI-only Baseline ---")
    set_seed(seed)
    mri_cfg = config.model.get("mri_encoder", {})
    mri_model = MRINetwork(
        in_channels=mri_cfg.get("in_channels", 1),
        feature_dim=mri_cfg.get("feature_dim", 128),
        num_classes=num_classes,
        dropout=mri_cfg.get("dropout", 0.2),
    )
    mri_trainer = MRITrainer(
        model=mri_model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=config.training.get("device", "auto"),
        logger=logger,
    )
    mri_trainer.fit(num_epochs=epochs)
    mri_test_trainer = MRITrainer(
        model=mri_model,
        train_loader=test_loader,
        val_loader=test_loader,
        device=config.training.get("device", "auto"),
        logger=logger,
    )
    mri_metrics = mri_test_trainer.validate()

    # --------------------------------------------------
    # Experiment B: Clinical-only Model
    # --------------------------------------------------
    logger.info("\n--- Running Experiment B: Clinical-only Baseline ---")
    set_seed(seed)
    clin_cfg = config.model.get("clinical_net", {})
    clin_model = ClinicalNetwork(
        in_features=clin_cfg.get("in_features", 7),
        hidden_dims=clin_cfg.get("hidden_dims", [64, 32]),
        feature_dim=clin_cfg.get("feature_dim", 32),
        num_classes=num_classes,
        dropout=clin_cfg.get("dropout", 0.1),
    )
    clin_trainer = ClinicalTrainer(
        model=clin_model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=config.training.get("device", "auto"),
        logger=logger,
    )
    clin_trainer.fit(num_epochs=epochs)
    clin_test_trainer = ClinicalTrainer(
        model=clin_model,
        train_loader=test_loader,
        val_loader=test_loader,
        device=config.training.get("device", "auto"),
        logger=logger,
    )
    clin_metrics = clin_test_trainer.validate()

    # --------------------------------------------------
    # Experiment C: Multimodal Fusion Model
    # --------------------------------------------------
    logger.info("\n--- Running Experiment C: Multimodal Fusion Model ---")
    set_seed(seed)
    fusion_cfg = config.model.get("fusion", {})
    multimodal_model = MultimodalFusionModel(
        mri_in_channels=mri_cfg.get("in_channels", 1),
        mri_feature_dim=mri_cfg.get("feature_dim", 128),
        clinical_in_features=clin_cfg.get("in_features", 7),
        clinical_feature_dim=clin_cfg.get("feature_dim", 32),
        fusion_hidden_dims=fusion_cfg.get("fusion_hidden_dims", [64, 32]),
        num_classes=num_classes,
        dropout=fusion_cfg.get("dropout", 0.2),
    )
    multimodal_trainer = MultimodalTrainer(
        model=multimodal_model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=config.training.get("device", "auto"),
        logger=logger,
    )
    multimodal_trainer.fit(num_epochs=epochs)
    mm_test_trainer = MultimodalTrainer(
        model=multimodal_model,
        train_loader=test_loader,
        val_loader=test_loader,
        device=config.training.get("device", "auto"),
        logger=logger,
    )
    mm_metrics = mm_test_trainer.validate()

    # --------------------------------------------------
    # Summary Comparison Table
    # --------------------------------------------------
    header = f"{'Model':<20} | {'Accuracy':<10} | {'Precision':<10} | {'Recall':<10} | {'F1 Score':<10} | {'ROC-AUC':<10}"
    divider = "-" * len(header)

    print("\n" + "=" * 80)
    print("FEDXAI PHASE 4 MODEL PERFORMANCE COMPARISON TABLE")
    print("=" * 80)
    print(header)
    print(divider)
    print(
        f"{'MRI-only':<20} | {mri_metrics['accuracy']:<10.4f} | {mri_metrics['precision']:<10.4f} | {mri_metrics['recall']:<10.4f} | {mri_metrics['f1_score']:<10.4f} | {mri_metrics['roc_auc']:<10.4f}"
    )
    print(
        f"{'Clinical-only':<20} | {clin_metrics['accuracy']:<10.4f} | {clin_metrics['precision']:<10.4f} | {clin_metrics['recall']:<10.4f} | {clin_metrics['f1_score']:<10.4f} | {clin_metrics['roc_auc']:<10.4f}"
    )
    print(
        f"{'Multimodal Fusion':<20} | {mm_metrics['accuracy']:<10.4f} | {mm_metrics['precision']:<10.4f} | {mm_metrics['recall']:<10.4f} | {mm_metrics['f1_score']:<10.4f} | {mm_metrics['roc_auc']:<10.4f}"
    )
    print("=" * 80)
    print("Multimodal Confusion Matrix:")
    print(mm_metrics.get("confusion_matrix"))
    print("=" * 80 + "\n")

    logger.info("Phase 4 Multimodal Baseline Experiment completed successfully!")


if __name__ == "__main__":
    run_experiment()
