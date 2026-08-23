"""Runnable experiment script launching 3-client, 5-round FedAvg Federated Learning simulation for FedXAI Phase 6."""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ml.config.config import load_config
from ml.federated.coordinator import FederatedCoordinator
from ml.utils.logger import setup_logger
from ml.utils.seed import set_seed


def main() -> None:
    """Run FedAvg federated learning simulation across simulated healthcare clients."""
    config = load_config()
    logger = setup_logger(
        "FederatedSimulationExperiment",
        log_file="logs/federated_simulation_experiment.log",
    )

    fl_cfg = config.federated_learning
    seed = config.seed
    set_seed(seed)

    save_dir = os.path.join(config.training.get("save_dir", "experiments"), "fl_baseline_run")

    coordinator = FederatedCoordinator(
        num_clients=fl_cfg.get("num_clients", 3),
        clients_per_round=fl_cfg.get("clients_per_round", 3),
        num_rounds=fl_cfg.get("num_rounds", 5),
        local_epochs=fl_cfg.get("local_epochs", 2),
        learning_rate=fl_cfg.get("learning_rate", 0.001),
        partition_strategy=fl_cfg.get("partition_strategy", "iid"),
        model_type="multimodal",
        seed=seed,
        save_dir=save_dir,
        logger=logger,
    )

    history = coordinator.run_federated_simulation()

    print("\n" + "=" * 80)
    print("FEDXAI PHASE 6 FEDERATED LEARNING SIMULATION SUMMARY")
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
