"""Reviewer experiments on real ADNI (clinical model): items 21, 22 and 20.

For every seed x feature set x setting (centralised, FL IID, FL non-IID) it trains the
clinical model and scores it on the held-out test subjects.

    python -m scripts.run_reviewer_experiments --csv-path data/adni_clinical_merged.csv --seeds 5

Writes to --out:
    runs.csv       one row per run (test metrics)
    summary.csv    mean and std per feature set x setting (the numbers for Tables II/III)
    rounds.json    per-round validation metrics of every FL run (raw logs for Fig. 2)
    counts.json    subjects / samples / class counts per split for each seed
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app")))

from ml.data.clinical_preprocessor import ClinicalPreprocessor
from ml.data.dataloader import create_dataloaders
from ml.data.dataset_splitter import split_dataset_by_subject
from ml.data.real_adni_dataset import RealADNIDataset
from ml.federated.coordinator import FederatedCoordinator
from ml.models import ClinicalNetwork
from ml.training import ClinicalTrainer
from ml.utils.logger import setup_logger
from ml.utils.seed import set_seed

FEATURE_SETS = {
    "all": ["age", "mmse", "cdr_sb", "adas_cog13", "faq"],
    "no_cognitive": ["age", "faq"],  # MMSE, CDR-SB and ADAS-Cog13 removed
}
METRICS = ["accuracy", "f1_score", "precision", "recall", "roc_auc"]


def split_counts(dataset, splits):
    labels = np.array([m["label"] for m in dataset.samples_meta])
    subjects = dataset.get_subject_ids()
    out = {}
    for name, subset in zip(("train", "val", "test"), splits):
        idx = np.asarray(subset.indices)
        out[name] = {
            "subjects": int(len(np.unique(subjects[idx]))),
            "samples": int(len(idx)),
            "per_class_samples": {c: int((labels[idx] == i).sum()) for i, c in enumerate(["CN", "MCI", "AD"])},
        }
    return out


def centralised(dataset, seed, epochs, batch_size, lr, logger):
    set_seed(seed)
    train_ds, val_ds, test_ds = split_dataset_by_subject(dataset, 0.70, 0.15, 0.15, seed=seed)
    train_loader, val_loader, test_loader = create_dataloaders(train_ds, val_ds, test_ds, batch_size=batch_size, num_workers=0)
    model = ClinicalNetwork(in_features=int(dataset[0]["clinical"].shape[0]), feature_dim=32, num_classes=3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    trainer = ClinicalTrainer(model=model, train_loader=train_loader, val_loader=val_loader, optimizer=optimizer,
                              device="auto", save_dir=os.path.join("experiments", "reviewer_tmp"), logger=logger)
    trainer.fit(num_epochs=epochs)
    trainer.val_loader = test_loader
    return trainer.validate(), split_counts(dataset, (train_ds, val_ds, test_ds))


def federated(dataset, seed, strategy, args, logger):
    coordinator = FederatedCoordinator(
        num_clients=3, clients_per_round=3, num_rounds=args.rounds, local_epochs=args.local_epochs,
        learning_rate=args.lr, partition_strategy=strategy, model_type="clinical",
        dp_enabled=args.enable_dp, seed=seed, dataset=dataset,
        save_dir=os.path.join("experiments", "reviewer_tmp"), logger=logger,
    )
    history = coordinator.run_federated_simulation()
    rounds = [{"round": r["round"], **{k: r["global_metrics"].get(k) for k in METRICS + ["val_loss"]},
               "clients": [{"client": c["client_id"], "n": c["num_samples"], **c["metrics"]} for c in r["client_updates"]]}
              for r in history]
    return coordinator.test_metrics, rounds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv-path", default="data/adni_clinical_merged.csv")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=10, help="centralised epochs")
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--local-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--enable-dp", action="store_true")
    parser.add_argument("--out", default="experiments/reviewer")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    logger = setup_logger("ReviewerExperiments", log_file=os.path.join(args.out, "run.log"))
    runs, round_logs, counts = [], {}, {}

    for feature_set, numerical in FEATURE_SETS.items():
        dataset = RealADNIDataset(
            csv_path=args.csv_path, subject_col="subject_id", visit_col="visit_code", label_col="diagnosis_code",
            load_mri=False,
            clinical_preprocessor=ClinicalPreprocessor(numerical_features=numerical, categorical_features=["gender", "apoe4"]),
        )
        for seed in range(args.seeds):
            logger.info(f"=== features={feature_set} seed={seed} ===")
            metrics, counts[f"seed{seed}"] = centralised(dataset, seed, args.epochs, args.batch_size, args.lr, logger)
            runs.append({"features": feature_set, "setting": "centralised", "seed": seed, **{k: metrics[k] for k in METRICS}})
            for strategy in ("iid", "non_iid"):
                metrics, rounds = federated(dataset, seed, strategy, args, logger)
                runs.append({"features": feature_set, "setting": f"fl_{strategy}", "seed": seed, **{k: metrics[k] for k in METRICS}})
                round_logs[f"{feature_set}/fl_{strategy}/seed{seed}"] = rounds
            pd.DataFrame(runs).to_csv(os.path.join(args.out, "runs.csv"), index=False)  # keep partial results

    df = pd.DataFrame(runs)
    summary = df.groupby(["features", "setting"])[METRICS].agg(["mean", "std"]).round(4)
    summary.to_csv(os.path.join(args.out, "summary.csv"))
    with open(os.path.join(args.out, "rounds.json"), "w") as f:
        json.dump(round_logs, f, indent=1)
    with open(os.path.join(args.out, "counts.json"), "w") as f:
        json.dump(counts, f, indent=1)
    print(summary.to_string())


if __name__ == "__main__":
    main()
