"""Do richer MRI measures help? Paired comparison on the ADNI baseline cohort.

Usage:
    python -m scripts.compare_mri_measures --adni-dir data/adni --seeds 10 --first-seed 10 --workers 4

Every arm trains on the same patients, labels, splits and initial weights (same seeds) with
the FederationConfig defaults; only the MRI inputs differ (ml/data/mri_regions.py):
    current    the four volumes the model uses today
    signature  current + AD-signature cortical thickness + amygdala volume
    regional   current + thickness of seven regions + amygdala volume
Prints, on test patients, mean +/- std over seeds and the paired difference from "current"
with a Wilcoxon signed-rank p-value, with and without DP-SGD.
"""

import argparse
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ARMS = {
    "current": [],
    "signature": ["signature_thickness", "amygdala"],
    "regional": ["entorhinal_thickness", "parahippocampal_thickness", "fusiform_thickness", "inferior_temporal_thickness",
                 "middle_temporal_thickness", "precuneus_thickness", "inferior_parietal_thickness", "amygdala"],
}
_RECORDS = None


def _init(path: str) -> None:
    global _RECORDS
    import torch
    torch.set_num_threads(1)
    _RECORDS = pd.read_pickle(path)


def _set_inputs(names) -> None:
    from ml.data import mri_regions
    from ml.data.cohort import FEATURE_BY_NAME, FEATURES, MODEL_FEATURES, VOLUMETRIC_FEATURES
    extra = {f.name for f in mri_regions.MRI_FEATURES}
    for shared in (MODEL_FEATURES, VOLUMETRIC_FEATURES):
        shared[:] = [n for n in shared if n not in extra]
    FEATURES[:] = [f for f in FEATURES if f.name not in extra]
    for n in extra:
        FEATURE_BY_NAME.pop(n, None)
    mri_regions.use_mri_features(names)


def _run(job):
    arm, seed, dp = job
    from ml.federated.federation import FederationConfig, run_federation
    _set_inputs(ARMS[arm])
    report = run_federation(FederationConfig(seed=seed, dp_enabled=dp), _RECORDS, compare_local_only=False).report
    c = report["consortium"]
    eps = max((m["epsilon"] or 0) for m in report["sites"].values()) if dp else None
    return arm, seed, dp, {k: c.get(k) for k in ("pr_auc", "roc_auc", "recall_at_threshold", "specificity_at_threshold", "ece")}, eps


def site_records(cohort: pd.DataFrame):
    from ml.data import adni, mri_regions
    from ml.data.cohort import FEATURES
    cohort = cohort.assign(site_id=adni.assign_nodes(cohort), subject_id=cohort["ptid"])
    features = [f.name for f in FEATURES] + [f.name for f in mri_regions.MRI_FEATURES]
    columns = ["subject_id", "site_id", "diagnosis"] + [c for c in features if c in cohort] + [
        "converted_24m", "phase", "adni_site", "freesurfer"]
    return {node: rows[columns].reset_index(drop=True) for node, rows in cohort.groupby("site_id")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--adni-dir", default="data/adni")
    parser.add_argument("--cohort", help="pickled baseline cohort with the MRI measures (skips rebuilding it)")
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--first-seed", type=int, default=10)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--arms", default=",".join(ARMS), help="comma-separated arms; 'current' is the reference")
    parser.add_argument("--dp", choices=["both", "on", "off"], default="both")
    args = parser.parse_args()
    arms = args.arms.split(",")
    modes = {"both": (True, False), "on": (True,), "off": (False,)}[args.dp]

    from ml.data import adni, mri_regions
    if args.cohort:
        cohort = pd.read_pickle(args.cohort)
    else:
        cohort = adni.build_baseline_cohort(args.adni_dir)
        mri_regions.add_mri_measures(cohort, args.adni_dir)
    path = os.path.join(os.path.dirname(args.cohort or "."), ".mri_records.pkl")
    pd.to_pickle(site_records(cohort), path)
    labelled = cohort.loc[cohort["diagnosis"] == "MCI", "converted_24m"].dropna()
    print(f"baseline cohort: {len(labelled)} labelled MCI patients, {int(labelled.sum())} converters "
          f"(prevalence {labelled.mean():.3f} = PR-AUC of a random model)")

    seeds = range(args.first_seed, args.first_seed + args.seeds)
    jobs = [(arm, seed, dp) for dp in modes for arm in arms for seed in seeds]
    with Pool(args.workers, initializer=_init, initargs=(path,)) as pool:
        results = pool.map(_run, jobs, chunksize=1)
    os.remove(path)

    for dp in modes:
        print(f"\n{'With DP-SGD' if dp else 'Without DP'}")
        print(f"{'arm':<10} {'PR-AUC':>13} {'ROC-AUC':>13} {'recall/spec at thr.':>20} {'ECE':>6} {'max eps':>8}  vs current (PR-AUC)")
        by_arm = {arm: sorted((r for r in results if r[0] == arm and r[2] == dp), key=lambda r: r[1]) for arm in arms}
        base = np.array([r[3]["pr_auc"] for r in by_arm["current"]])
        for arm, runs in by_arm.items():
            m = lambda k: np.array([r[3][k] for r in runs], dtype=float)  # noqa: E731
            pr = m("pr_auc")
            line = (f"{arm:<10} {pr.mean():.3f}±{pr.std():.3f} {m('roc_auc').mean():.3f}±{m('roc_auc').std():.3f} "
                    f"{np.nanmean(m('recall_at_threshold')):>9.3f}/{np.nanmean(m('specificity_at_threshold')):.3f} "
                    f"{np.nanmean(m('ece')):>6.3f} {max(r[4] for r in runs) if dp else float('nan'):>8.2f}")
            if arm != "current":
                diff = pr - base
                p = wilcoxon(pr, base).pvalue if np.any(diff != 0) else 1.0
                line += f"  {diff.mean():+.4f} (better in {int((diff > 0).sum())}/{len(diff)} seeds, p={p:.3f})"
            print(line)


if __name__ == "__main__":
    main()
