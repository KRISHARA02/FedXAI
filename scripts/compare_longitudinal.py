"""Does change over time help? Paired comparison on the ADNI month-12 landmark cohort.

Usage:
    python -m scripts.compare_longitudinal --adni-dir data/adni --seeds 10 --first-seed 10 --workers 4

Every arm trains on the same patients, labels, splits and initial weights (same seeds); the
only difference is the model inputs (app/ml/data/longitudinal.py):
    single   cognitive scores and volumes at the month-12 visit, as a one-visit model sees them
    core     single + MMSE and hippocampal-volume change since baseline
    all      single + all six change features
Settings are the FederationConfig defaults. With DP-SGD, the noise multiplier is the smallest
one keeping every site's epsilon <= --budget for these (smaller) training sets, shared by all
arms. Prints, on test patients, mean +/- std over seeds and the paired difference from
"single" with a Wilcoxon signed-rank p-value.
"""

import argparse
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ARMS = {
    "single": [],
    "core": ["mmse_change", "hippocampus_change"],
    "all": ["mmse_change", "adas_cog13_change", "cdr_sb_change", "faq_change", "hippocampus_change", "ventricles_change"],
}
_RECORDS = None


def _init(path: str) -> None:
    global _RECORDS
    import torch
    torch.set_num_threads(1)
    _RECORDS = pd.read_pickle(path)


def _set_inputs(names) -> None:
    """The original 19 model inputs (as when this experiment was run) plus the named change features."""
    from ml.data import longitudinal
    from ml.data.cohort import FEATURES, LEGACY_MODEL_FEATURES, MODEL_FEATURES, VOLUMETRIC_FEATURES
    MODEL_FEATURES[:] = LEGACY_MODEL_FEATURES
    VOLUMETRIC_FEATURES[:] = [f.name for f in FEATURES if f.volumetric and f.name in MODEL_FEATURES]
    longitudinal.use_change_features(names)


def _run(job):
    arm, seed, dp, noise = job
    from ml.federated.federation import FederationConfig, run_federation
    _set_inputs(ARMS[arm])
    cfg = FederationConfig(seed=seed, dp_enabled=dp, **({"noise_multiplier": noise} if dp else {}))
    report = run_federation(cfg, _RECORDS, compare_local_only=False).report
    c = report["consortium"]
    eps = max((m["epsilon"] or 0) for m in report["sites"].values()) if dp else None
    return arm, seed, dp, {k: c.get(k) for k in ("pr_auc", "roc_auc", "recall_at_threshold", "specificity_at_threshold", "ece")}, eps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--adni-dir", default="data/adni")
    parser.add_argument("--cohort", help="pickled landmark cohort (skips rebuilding it)")
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--first-seed", type=int, default=10)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--budget", type=float, default=5.0)
    args = parser.parse_args()

    from ml.data import longitudinal
    from ml.federated.federation import FederationConfig, SiteNode
    from scripts.tune_dp import smallest_noise

    cohort = pd.read_pickle(args.cohort) if args.cohort else longitudinal.build_landmark_cohort(args.adni_dir)
    records = longitudinal.to_site_records(cohort)
    path = os.path.join(os.path.dirname(args.cohort or "."), ".landmark_records.pkl")
    pd.to_pickle(records, path)

    defaults = FederationConfig()
    labelled = cohort["converted_24m"].dropna()
    train_sizes = [len(SiteNode(s, r, "progression").train_df) for s, r in records.items()]
    noise = smallest_noise(train_sizes, defaults.batch_size, defaults.rounds, defaults.local_epochs, args.budget)
    print(f"landmark cohort: {len(labelled)} labelled MCI patients, {int(labelled.sum())} converters "
          f"(prevalence {labelled.mean():.3f} = PR-AUC of a random model); train sizes {train_sizes}")
    print(f"defaults: {defaults.algorithm}, {defaults.rounds} rounds, lr {defaults.learning_rate}, clip {defaults.clip_norm}; "
          f"DP noise {noise} (default {defaults.noise_multiplier}) for epsilon <= {args.budget}")

    seeds = range(args.first_seed, args.first_seed + args.seeds)
    jobs = [(arm, seed, dp, noise) for dp in (True, False) for arm in ARMS for seed in seeds]
    with Pool(args.workers, initializer=_init, initargs=(path,)) as pool:
        results = pool.map(_run, jobs, chunksize=1)
    os.remove(path)

    for dp in (True, False):
        print(f"\n{'With DP-SGD' if dp else 'Without DP'}")
        print(f"{'arm':<7} {'PR-AUC':>13} {'ROC-AUC':>13} {'recall/spec at thr.':>20} {'ECE':>6} {'max eps':>8}  vs single (PR-AUC)")
        by_arm = {arm: sorted((r for r in results if r[0] == arm and r[2] == dp), key=lambda r: r[1]) for arm in ARMS}
        base = np.array([r[3]["pr_auc"] for r in by_arm["single"]])
        for arm, runs in by_arm.items():
            m = lambda k: np.array([r[3][k] for r in runs], dtype=float)  # noqa: E731
            pr = m("pr_auc")
            line = (f"{arm:<7} {pr.mean():.3f}±{pr.std():.3f} {m('roc_auc').mean():.3f}±{m('roc_auc').std():.3f} "
                    f"{np.nanmean(m('recall_at_threshold')):>9.3f}/{np.nanmean(m('specificity_at_threshold')):.3f} "
                    f"{np.nanmean(m('ece')):>6.3f} {max(r[4] for r in runs) if dp else float('nan'):>8.2f}")
            if arm != "single":
                diff = pr - base
                p = wilcoxon(pr, base).pvalue if np.any(diff != 0) else 1.0
                line += f"  {diff.mean():+.4f} (better in {int((diff > 0).sum())}/{len(diff)} seeds, p={p:.3f})"
            print(line)


if __name__ == "__main__":
    main()
