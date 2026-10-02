"""Compare FedAvg, FedProx and SCAFFOLD on the synthetic cohort over several seeds (PRD section 5.7).

Usage:
    python -m scripts.compare_aggregation --seeds 5 --rounds 10
    python -m scripts.compare_aggregation --no-dp
    python -m scripts.compare_aggregation --data sites   # data/sites/ (e.g. built from ADNI)

Prints mean +/- std of the held-out PR-AUC per site and for the consortium, and
the gain of each site over training on its own data alone.
"""

import argparse

import numpy as np

from ml.data.cohort import SITES, generate_site_cohort, load_site_records
from ml.federated.federation import FederationConfig, run_federation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--task", choices=["progression", "staging"], default="progression")
    parser.add_argument("--no-dp", action="store_true", help="train without DP-SGD")
    parser.add_argument("--data", choices=["synthetic", "sites"], default="synthetic",
                        help="synthetic cohort, or the records in data/sites/ (scripts/build_adni_cohort.py)")
    args = parser.parse_args()

    if args.data == "sites":
        records = {site.site_id: load_site_records(site.site_id) for site in SITES}
    else:
        records = {site.site_id: generate_site_cohort(site) for site in SITES}
    metric = "pr_auc" if args.task == "progression" else "balanced_accuracy"
    print(f"data={args.data} task={args.task} metric={metric} rounds={args.rounds} seeds={args.seeds} dp={not args.no_dp}")
    print(f"{'algorithm':<10} {'consortium':>16} " + " ".join(f"{s.site_id:>24}" for s in SITES))

    for algorithm in ("fedavg", "fedprox", "scaffold"):
        consortium, per_site, gains, epsilons = [], {s.site_id: [] for s in SITES}, {s.site_id: [] for s in SITES}, []
        for seed in range(args.seeds):
            cfg = FederationConfig(task=args.task, algorithm=algorithm, rounds=args.rounds, seed=seed, dp_enabled=not args.no_dp)
            report = run_federation(cfg, records).report
            consortium.append(report["consortium"][metric])
            for site_id, m in report["sites"].items():
                per_site[site_id].append(m[metric])
                gains[site_id].append(m[metric] - m[f"local_only_{metric}"])
                if m["epsilon"] is not None:
                    epsilons.append(m["epsilon"])
        cells = [f"{np.mean(v):.3f}±{np.std(v):.3f} ({np.mean(gains[k]) * 100:+.1f})" for k, v in per_site.items()]
        print(f"{algorithm:<10} {np.mean(consortium):>9.3f}±{np.std(consortium):.3f} " + " ".join(f"{c:>24}" for c in cells))
        if epsilons:
            print(f"{'':<10} max site epsilon {max(epsilons):.2f}")
    print("Per site: mean±std, and in brackets the gain in points over training on that site alone.")


if __name__ == "__main__":
    main()
