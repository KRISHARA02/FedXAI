"""ClinicalTrainer engine for Clinical/Cognitive neural network in FedXAI."""

import os
from typing import Dict, List, Optional
import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler
from torch.utils.data import DataLoader
from ml.evaluation.metrics import compute_metrics
from ml.training.base import BaseTrainer
from ml.utils.logger import setup_logger


class ClinicalTrainer(BaseTrainer):
    """Centralized Trainer for Tabular Clinical/Cognitive Neural Network Model."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: Optional[nn.Module] = None,
        optimizer: Optional[Optimizer] = None,
        scheduler: Optional[_LRScheduler] = None,
        device: str = "auto",
        save_dir: str = "experiments",
        logger: Optional[object] = None,
    ) -> None:
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.save_dir = save_dir
        self.logger = logger or setup_logger("ClinicalTrainer")

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model.to(self.device)
        self.criterion = criterion or nn.CrossEntropyLoss()
        self.optimizer = optimizer or torch.optim.AdamW(self.model.parameters(), lr=1e-3, weight_decay=1e-4)
        self.scheduler = scheduler

        os.makedirs(self.save_dir, exist_ok=True)
        self.best_val_f1 = -1.0

    def train_epoch(self) -> Dict[str, float]:
        self.model.train()
        total_loss = 0.0
        correct = 0
        total_samples = 0

        for batch in self.train_loader:
            clinical = batch["clinical"].to(self.device)
            labels = batch["label"].to(self.device)

            self.optimizer.zero_grad()
            logits = self.model(clinical)
            loss = self.criterion(logits, labels)
            loss.backward()
            self.optimizer.step()

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total_samples += batch_size

        avg_loss = total_loss / max(total_samples, 1)
        accuracy = correct / max(total_samples, 1)
        return {"train_loss": avg_loss, "train_acc": accuracy}

    def validate(self) -> Dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        total_samples = 0
        all_preds = []
        all_labels = []
        all_probs = []

        with torch.no_grad():
            for batch in self.val_loader:
                clinical = batch["clinical"].to(self.device)
                labels = batch["label"].to(self.device)

                logits = self.model(clinical)
                loss = self.criterion(logits, labels)

                batch_size = labels.size(0)
                total_loss += loss.item() * batch_size
                total_samples += batch_size

                probs = torch.softmax(logits, dim=1)
                preds = logits.argmax(dim=1)

                all_preds.extend(preds.cpu().tolist())
                all_labels.extend(labels.cpu().tolist())
                all_probs.extend(probs.cpu().tolist())

        avg_loss = total_loss / max(total_samples, 1)
        metrics = compute_metrics(all_labels, all_preds, all_probs)
        metrics["val_loss"] = avg_loss
        return metrics

    def fit(self, num_epochs: int = 5) -> List[Dict[str, float]]:
        history = []
        self.logger.info(f"Starting Clinical Model Training on Device: {self.device} for {num_epochs} Epochs...")

        for epoch in range(1, num_epochs + 1):
            train_metrics = self.train_epoch()
            val_metrics = self.validate()

            if self.scheduler is not None:
                self.scheduler.step()

            epoch_log = {
                "epoch": epoch,
                **train_metrics,
                **val_metrics,
            }
            history.append(epoch_log)

            self.logger.info(
                f"Epoch [{epoch:02d}/{num_epochs:02d}] "
                f"Train Loss: {train_metrics['train_loss']:.4f} | Train Acc: {train_metrics['train_acc']:.4f} | "
                f"Val Loss: {val_metrics['val_loss']:.4f} | Val Acc: {val_metrics['accuracy']:.4f} | "
                f"Val F1: {val_metrics['f1_score']:.4f} | Val ROC-AUC: {val_metrics['roc_auc']:.4f}"
            )

            if val_metrics["f1_score"] > self.best_val_f1:
                self.best_val_f1 = val_metrics["f1_score"]
                checkpoint_path = os.path.join(self.save_dir, "clinical_baseline_best.pt")
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": self.model.state_dict(),
                        "optimizer_state_dict": self.optimizer.state_dict(),
                        "val_f1": self.best_val_f1,
                    },
                    checkpoint_path,
                )
                self.logger.info(f"  --> Saved new best checkpoint to {checkpoint_path} (Val F1: {self.best_val_f1:.4f})")

        return history
