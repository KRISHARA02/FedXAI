"""Baseline experiment script training Clinical/Cognitive neural network model on mock dataset for FedXAI Phase 3."""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app")))

import torch
from ml.config.config import load_config
from ml.data import MockADNIDataset, create_dataloaders, split_dataset_by_subject
from ml.models import ClinicalNetwork
from ml.training import ClinicalTrainer
from ml.utils.logger import setup_logger
from ml.utils.seed import set_seed


def run_experiment() -> None:
    """Run baseline Clinical model training and evaluation experiment."""
    config = load_config()
    logger = setup_logger("ClinicalBaselineExperiment", log_file="logs/clinical_baseline_experiment.log")

    logger.info("==================================================")
    logger.info("FedXAI Phase 3: Clinical Baseline Model Training Experiment")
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

    model_cfg = config.model.get("clinical_net", {})
    in_features = model_cfg.get("in_features", 7)
    hidden_dims = model_cfg.get("hidden_dims", [64, 32])
    feature_dim = model_cfg.get("feature_dim", 32)
    num_classes = config.dataset.get("target", {}).get("num_classes", 3)

    clinical_model = ClinicalNetwork(
        in_features=in_features,
        hidden_dims=hidden_dims,
        feature_dim=feature_dim,
        num_classes=num_classes,
        dropout=model_cfg.get("dropout", 0.1),
    )

    trainer = ClinicalTrainer(
        model=clinical_model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=config.training.get("device", "auto"),
        save_dir=config.training.get("save_dir", "experiments"),
        logger=logger,
    )

    epochs = 5
    logger.info(f"Executing Training Loop for {epochs} Epochs...")
    trainer.fit(num_epochs=epochs)

    test_trainer = ClinicalTrainer(
        model=clinical_model,
        train_loader=test_loader,
        val_loader=test_loader,
        device=config.training.get("device", "auto"),
        logger=logger,
    )
    test_metrics = test_trainer.validate()

    logger.info(f"  - Test Loss     : {test_metrics['val_loss']:.4f}")
    logger.info(f"  - Test Accuracy : {test_metrics['accuracy']:.4f}")
    logger.info(f"  - Test Precision: {test_metrics['precision']:.4f}")
    logger.info(f"  - Test Recall   : {test_metrics['recall']:.4f}")
    logger.info(f"  - Test F1 Score : {test_metrics['f1_score']:.4f}")
    logger.info(f"  - Test ROC-AUC  : {test_metrics['roc_auc']:.4f}")
    logger.info("Phase 3 Clinical Baseline Experiment completed successfully!")


if __name__ == "__main__":
    run_experiment()
