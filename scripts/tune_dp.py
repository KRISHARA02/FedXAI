"""Tune the DP-SGD training settings on validation patients, within the privacy budget.

Usage:
    python -m scripts.tune_dp --data sites --seeds 5 --workers 4

Stage 1 tries every combination of algorithm, batch size, learning rate and clip norm
(10 rounds, 1 local epoch). Stage 2 takes the best settings of each algorithm and varies
the number of rounds and local epochs. For every combination the noise multiplier is the
smallest one that keeps every site's epsilon <= the budget, because with the budget fixed
the least noise is the best use of it.

Settings are ranked by the consortium PR-AUC on the *validation* patients, averaged over
seeds (each seed is a different split). Test patients are never looked at here; confirm
the chosen setting on them with scripts.compare_aggregation.
"""

import argparse
import itertools
import os
from multiprocessing import Pool

import numpy as np

from ml.data.cohort import SITES, generate_site_cohort, load_site_records
from ml.federated.federation import FederationConfig, SiteNode, run_federation
from ml.federated.privacy import dp_sgd_epsilon

_RECORDS = None


def _records(data: str):
    if data == "sites":
        return {s.site_id: load_site_records(s.site_id) for s in SITES}
    return {s.site_id: generate_site_cohort(s) for s in SITES}


def _init(data: str) -> None:
    global _RECORDS
    import torch
    torch.set_num_threads(1)
    _RECORDS = _records(data)


def _steps(n: int, batch: int, rounds: int, epochs: int) -> int:
    per_epoch = n // batch + (1 if n % batch >= 2 else 0)  # batches of one patient are skipped
    return rounds * epochs * per_epoch


def smallest_noise(train_sizes, batch, rounds, epochs, budget, delta=1e-5) -> float:
    """Smallest noise multiplier (to 0.05) keeping every site's epsilon within the budget."""
    def worst(sigma):
        return max(dp_sgd_epsilon(batch / n, sigma, _steps(n, batch, rounds, epochs), delta) for n in train_sizes)
    low, high = 0.3, 20.0
    if worst(high) > budget:
        return float("nan")
    for _ in range(40):
        mid = (low + high) / 2
        low, high = (low, mid) if worst(mid) <= budget else (mid, high)
    return float(np.ceil(high * 20) / 20)


def _run(job):
    settings, seed = job
    report = run_federation(FederationConfig(seed=seed, **settings), _RECORDS, compare_local_only=False).report
    worst = max(m["epsilon"] for m in report["sites"].values())
    return settings, seed, report["validation"]["pr_auc"], worst


def evaluate(jobs, workers, data):
    with Pool(workers, initializer=_init, initargs=(data,)) as pool:
        results = pool.map(_run, jobs, chunksize=1)
    table = {}
    for settings, _, score, eps in results:
        key = tuple(sorted(settings.items()))
        table.setdefault(key, {"scores": [], "eps": []})
        table[key]["scores"].append(score)
        table[key]["eps"].append(eps)
    rows = [(dict(k), np.mean(v["scores"]), np.std(v["scores"]), max(v["eps"])) for k, v in table.items()]
    return sorted(rows, key=lambda r: -r[1])


def show(rows, limit):
    print(f"{'algorithm':<9} {'batch':>5} {'lr':>5} {'clip':>5} {'rounds':>6} {'epochs':>6} {'noise':>6} "
          f"{'val PR-AUC':>15} {'max eps':>8}")
    for s, mean, std, eps in rows[:limit]:
        print(f"{s['algorithm']:<9} {s['batch_size']:>5} {s['learning_rate']:>5} {s['clip_norm']:>5} {s['rounds']:>6} "
              f"{s['local_epochs']:>6} {s['noise_multiplier']:>6} {mean:>8.3f}±{std:.3f} {eps:>8.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", choices=["synthetic", "sites"], default="synthetic")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--budget", type=float, default=5.0, help="largest epsilon any site may reach")
    parser.add_argument("--top", type=int, default=3, help="settings per algorithm carried into stage 2")
    args = parser.parse_args()

    records = _records(args.data)
    train_sizes = [len(SiteNode(s, r, "progression").train_df) for s, r in records.items()]

    def settings(algorithm, batch, lr, clip, rounds, epochs):
        noise = smallest_noise(train_sizes, batch, rounds, epochs, args.budget)
        return {"algorithm": algorithm, "batch_size": batch, "learning_rate": lr, "clip_norm": clip,
                "rounds": rounds, "local_epochs": epochs, "noise_multiplier": noise, "dp_enabled": True}

    seeds = range(args.seeds)
    stage1 = [settings(a, b, lr, c, 10, 1) for a, b, lr, c in itertools.product(
        ("fedavg", "scaffold"), (8, 16, 32, 64), (0.05, 0.1, 0.2, 0.5), (0.5, 1.0, 2.0))]
    stage1 = [s for s in stage1 if np.isfinite(s["noise_multiplier"])]
    print(f"Stage 1: {len(stage1)} settings x {args.seeds} seeds, train sizes per site {train_sizes}")
    rows1 = evaluate([(s, seed) for s in stage1 for seed in seeds], args.workers, args.data)
    show(rows1, 15)

    best = []
    for algorithm in ("fedavg", "scaffold"):
        best += [r[0] for r in rows1 if r[0]["algorithm"] == algorithm][:args.top]
    stage2 = []
    for s in best:
        for rounds, epochs in itertools.product((10, 20, 40), (1, 2)):
            candidate = settings(s["algorithm"], s["batch_size"], s["learning_rate"], s["clip_norm"], rounds, epochs)
            if np.isfinite(candidate["noise_multiplier"]) and candidate not in stage2:
                stage2.append(candidate)
    print(f"\nStage 2: {len(stage2)} settings x {args.seeds} seeds")
    rows2 = evaluate([(s, seed) for s in stage2 for seed in seeds], args.workers, args.data)
    show(rows2, 15)


if __name__ == "__main__":
    main()
