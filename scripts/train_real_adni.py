"""Training script for Clinical MLP and Multimodal models on the Real ADNI dataset.

Features:
  - Loads real ADNI clinical data (16,318 records across 3,700 subjects)
  - Subject-level train/validation/test split to prevent data leakage
  - Trains Clinical MLP or Multimodal Fusion neural network
  - Evaluates test accuracy, macro F1-score, precision, recall, and confusion matrix
  - Saves best model checkpoints to experiments/checkpoints/
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, Any

import torch
import torch.nn as nn
from sklearn.metrics import classification_report, f1_score, accuracy_score

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app")))

from ml.config.config import load_config
from ml.data.real_adni_dataset import RealADNIDataset
from ml.data.dataset_splitter import split_dataset_by_subject
from ml.data.dataloader import create_dataloaders
from ml.models import ClinicalNetwork, MRINetwork, MultimodalFusionModel
from ml.training import ClinicalTrainer, MultimodalTrainer
from ml.utils.logger import setup_logger
from ml.utils.seed import set_seed


def train_real_adni_model(
    model_type: str = "clinical",
    csv_path: str = "data/adni_clinical_merged.csv",
    mri_dir: str = None,
    epochs: int = 10,
    batch_size: int = 32,
    lr: float = 1e-3,
    save_dir: str = "experiments",
    seed: int = 42,
) -> Dict[str, Any]:
    """Train and evaluate models on real ADNI dataset."""
    set_seed(seed)
    logger = setup_logger("RealADNI-Trainer")
    logger.info(f"=== Starting Real ADNI Training ({model_type.upper()}) ===")
    logger.info(f"Dataset path: {csv_path}")
    logger.info(f"Hyperparameters: Epochs={epochs}, BatchSize={batch_size}, LR={lr}, Seed={seed}")

    if model_type == "multimodal" and not mri_dir:
        raise ValueError("Multimodal training needs --mri-dir; without it RealADNIDataset generates fake, label-dependent MRI volumes.")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"ADNI CSV not found at {csv_path}. Run scripts/prepare_adni_dataset.py first.")

    # 1. Initialize Dataset
    logger.info("Initializing RealADNIDataset...")
    dataset = RealADNIDataset(
        csv_path=csv_path,
        mri_dir=mri_dir,
        subject_col="subject_id",
        visit_col="visit_code",
        label_col="diagnosis_code",
    )
    logger.info(f"Total samples loaded: {len(dataset)}")

    # 2. Subject-level split (70% train, 15% val, 15% test)
    logger.info("Splitting dataset by subject ID to prevent data leakage...")
    train_ds, val_ds, test_ds = split_dataset_by_subject(
        dataset,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=seed,
    )
    logger.info(f"Split sizes: Train={len(train_ds)}, Val={len(val_ds)}, Test={len(test_ds)}")

    # 3. Create DataLoaders
    train_loader, val_loader, test_loader = create_dataloaders(
        train_ds,
        val_ds,
        test_ds,
        batch_size=batch_size,
        num_workers=0,
        shuffle_train=True,
    )

    num_classes = 3
    num_clinical_features = 7  # [age, mmse, cdr_sb, adas_cog13, faq, gender, apoe4]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    # 4. Instantiate Model & Trainer
    if model_type == "clinical":
        model = ClinicalNetwork(
            in_features=num_clinical_features,
            hidden_dims=[128, 64, 32],
            feature_dim=32,
            num_classes=num_classes,
            dropout=0.2,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        trainer = ClinicalTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            device=device,
            save_dir=save_dir,
            logger=logger,
        )
    elif model_type == "multimodal":
        mri_model = MRINetwork(in_channels=1, feature_dim=128, num_classes=num_classes)
        clinical_model = ClinicalNetwork(in_features=num_clinical_features, feature_dim=32, num_classes=num_classes)
        model = MultimodalFusionModel(
            mri_encoder=mri_model.encoder,
            clinical_encoder=clinical_model.encoder,
            num_classes=num_classes,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        trainer = MultimodalTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            device=device,
            save_dir=save_dir,
            logger=logger,
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    # 5. Execute Training Loop
    logger.info("Executing training loop...")
    history = trainer.fit(num_epochs=epochs)

    # 6. Evaluation on Test Set
    logger.info("Running evaluation on Held-Out Test Set...")
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for batch in test_loader:
            labels = batch["label"].to(device)
            if model_type == "clinical":
                features = batch["clinical"].to(device)
                logits = model(features)
            else:
                mri = batch["mri"].to(device)
                clinical = batch["clinical"].to(device)
                logits = model(mri, clinical)

            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(labels.cpu().numpy())

    acc = accuracy_score(all_targets, all_preds)
    f1 = f1_score(all_targets, all_preds, average="macro")
    target_names = ["CN (Cognitively Normal)", "MCI (Mild Cognitive Impairment)", "AD (Alzheimer's Disease)"]
    report = classification_report(all_targets, all_preds, target_names=target_names, digits=4)

    logger.info("=== Test Set Evaluation Results ===")
    logger.info(f"Accuracy: {acc * 100:.2f}%")
    logger.info(f"Macro F1-Score: {f1:.4f}")
    logger.info(f"\n{report}")

    # 7. Save Checkpoint
    checkpoint_dir = os.path.join(save_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    ckpt_path = os.path.join(checkpoint_dir, f"real_adni_{model_type}_best.pt")
    torch.save({
        "model_state_dict": model.state_dict(),
        "model_type": model_type,
        "test_acc": acc,
        "test_f1": f1,
        "epochs": epochs,
    }, ckpt_path)
    logger.info(f"Saved best model checkpoint to {ckpt_path}")

    return {
        "accuracy": acc,
        "macro_f1": f1,
        "report": report,
        "checkpoint_path": ckpt_path,
        "history": history,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train model on Real ADNI Dataset")
    parser.add_argument("--model-type", choices=["clinical", "multimodal"], default="clinical")
    parser.add_argument("--csv-path", default="data/adni_clinical_merged.csv")
    parser.add_argument("--mri-dir", default=None)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--save-dir", default="experiments")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_real_adni_model(
        model_type=args.model_type,
        csv_path=args.csv_path,
        mri_dir=args.mri_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        save_dir=args.save_dir,
        seed=args.seed,
    )
