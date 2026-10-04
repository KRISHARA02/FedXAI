"""Runnable experiment script launching 3-client, 5-round FedAvg Federated Learning simulation for FedXAI Phase 6."""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app")))

from ml.config.config import load_config
from ml.federated.coordinator import FederatedCoordinator
from ml.utils.logger import setup_logger
from ml.utils.seed import set_seed


import argparse

def main() -> None:
    """Run FedAvg federated learning simulation across simulated healthcare clients."""
    parser = argparse.ArgumentParser(description="Run Federated Learning Simulation for FedXAI")
    parser.add_argument("--model-type", choices=["clinical", "multimodal", "mri"], default="clinical")
    parser.add_argument("--dataset-path", default="data/adni_clinical_merged.csv")
    parser.add_argument("--num-clients", type=int, default=5)
    parser.add_argument("--clients-per-round", type=int, default=3)
    parser.add_argument("--num-rounds", type=int, default=5)
    parser.add_argument("--local-epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--partition-strategy", choices=["iid", "non_iid"], default="non_iid")
    parser.add_argument("--enable-dp", action="store_true", default=False)
    parser.add_argument("--clip-norm", type=float, default=1.0)
    parser.add_argument("--noise-multiplier", type=float, default=1.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    config = load_config()
    logger = setup_logger(
        "FederatedSimulationExperiment",
        log_file="logs/federated_simulation_experiment.log",
    )

    seed = args.seed
    set_seed(seed)
    save_dir = os.path.join("experiments", "fl_adni_run")

    coordinator = FederatedCoordinator(
        num_clients=args.num_clients,
        clients_per_round=args.clients_per_round,
        num_rounds=args.num_rounds,
        local_epochs=args.local_epochs,
        learning_rate=args.lr,
        partition_strategy=args.partition_strategy,
        model_type=args.model_type,
        dp_enabled=args.enable_dp,
        dp_clip_norm=args.clip_norm,
        dp_noise_multiplier=args.noise_multiplier,
        dataset_path=args.dataset_path if os.path.exists(args.dataset_path) else None,
        seed=seed,
        save_dir=save_dir,
        logger=logger,
    )

    history = coordinator.run_federated_simulation()

    print("\n" + "=" * 80)
    print("FEDXAI FEDERATED LEARNING SIMULATION SUMMARY")
    print("=" * 80)
    header = f"{'Round':<8} | {'Clients':<12} | {'Global Acc':<12} | {'Global F1':<12} | {'Global ROC-AUC':<12}"
    print(header)
    print("-" * len(header))

    for r_info in history:
        r_num = r_info["round"]
        n_clients = len(r_info["selected_clients"])
        g_acc = r_info["global_metrics"].get("accuracy", 0.0)
        g_f1 = r_info["global_metrics"].get("f1_score", 0.0)
        g_auc = r_info["global_metrics"].get("roc_auc", 0.0)

        print(f"{r_num:<8} | {n_clients:<12} | {g_acc:<12.4f} | {g_f1:<12.4f} | {g_auc:<12.4f}")

    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
