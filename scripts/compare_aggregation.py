"""Compare FedAvg, FedProx and SCAFFOLD over several seeds (PRD section 5.7).

Usage:
    python -m scripts.compare_aggregation --seeds 10
    python -m scripts.compare_aggregation --no-dp
    python -m scripts.compare_aggregation --data sites   # data/sites/ (e.g. built from ADNI)
    python -m scripts.compare_aggregation --data sites --batch-size 32 --lr 0.2 --noise 2.25

Every algorithm sees the same seeds, so the same splits and initial weights: the
comparison is paired. Prints, on the test patients, the mean +/- std of the headline
metric per site and for the consortium, each site's gain over training on its own data
alone, recall and specificity at the validation-chosen threshold, calibration error, the
largest epsilon, and the paired difference from FedAvg with a Wilcoxon signed-rank p-value.
"""

import argparse

import numpy as np
from scipy.stats import wilcoxon

from ml.data.cohort import SITES, generate_site_cohort, load_site_records
from ml.federated.federation import FederationConfig, run_federation


def main() -> None:
    defaults = FederationConfig()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--task", choices=["progression", "staging"], default="progression")
    parser.add_argument("--data", choices=["synthetic", "sites"], default="synthetic",
                        help="synthetic cohort, or the records in data/sites/ (scripts/build_adni_cohort.py)")
    parser.add_argument("--algorithms", default="fedavg,fedprox,scaffold")
    parser.add_argument("--no-dp", action="store_true", help="train without DP-SGD")
    parser.add_argument("--rounds", type=int, default=defaults.rounds)
    parser.add_argument("--local-epochs", type=int, default=defaults.local_epochs)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--lr", type=float, default=defaults.learning_rate)
    parser.add_argument("--clip", type=float, default=defaults.clip_norm)
    parser.add_argument("--noise", type=float, default=defaults.noise_multiplier)
    args = parser.parse_args()

    if args.data == "sites":
        records = {site.site_id: load_site_records(site.site_id) for site in SITES}
    else:
        records = {site.site_id: generate_site_cohort(site) for site in SITES}
    metric = "pr_auc" if args.task == "progression" else "balanced_accuracy"
    settings = dict(task=args.task, rounds=args.rounds, local_epochs=args.local_epochs, batch_size=args.batch_size,
                    learning_rate=args.lr, clip_norm=args.clip, noise_multiplier=args.noise, dp_enabled=not args.no_dp)
    seeds = list(range(args.first_seed, args.first_seed + args.seeds))
    print(f"data={args.data} metric={metric} seeds={seeds[0]}-{seeds[-1]} " + " ".join(f"{k}={v}" for k, v in settings.items()))

    results = {}
    for algorithm in args.algorithms.split(","):
        runs = [run_federation(FederationConfig(algorithm=algorithm, seed=seed, **settings), records).report for seed in seeds]
        results[algorithm] = runs

    print(f"\n{'algorithm':<10} {'consortium':>14} " + " ".join(f"{s.site_id:>21}" for s in SITES))
    for algorithm, runs in results.items():
        cells = []
        for site in SITES:
            values = [r["sites"][site.site_id][metric] for r in runs]
            gains = [r["sites"][site.site_id][metric] - r["sites"][site.site_id][f"local_only_{metric}"] for r in runs]
            cells.append(f"{np.mean(values):.3f}±{np.std(values):.3f} ({np.mean(gains) * 100:+.1f})")
        consortium = [r["consortium"][metric] for r in runs]
        print(f"{algorithm:<10} {np.mean(consortium):>7.3f}±{np.std(consortium):.3f} " + " ".join(f"{c:>21}" for c in cells))
    print("Per site: mean±std, and in brackets the gain in points over training on that site alone.\n")

    baseline = np.array([r["consortium"][metric] for r in results.get("fedavg", [])])
    for algorithm, runs in results.items():
        line = [f"{algorithm:<10}"]
        if args.task == "progression":
            c = lambda key: np.mean([r["consortium"][key] for r in runs])  # noqa: E731
            line.append(f"recall/spec at threshold {c('recall_at_threshold'):.3f}/{c('specificity_at_threshold'):.3f}  "
                        f"ECE {c('ece'):.3f}  Brier {c('brier'):.3f}")
        if not args.no_dp:
            line.append(f"max epsilon {max(m['epsilon'] for r in runs for m in r['sites'].values()):.2f}")
        values = np.array([r["consortium"][metric] for r in runs])
        if algorithm != "fedavg" and len(baseline) == len(values):
            diff = values - baseline
            p = wilcoxon(values, baseline).pvalue if np.any(diff != 0) else 1.0
            line.append(f"vs FedAvg {diff.mean():+.4f} (better in {int((diff > 0).sum())}/{len(diff)} seeds, p={p:.3f})")
        print("  ".join(line))


if __name__ == "__main__":
    main()
