"""Unified network trained by the federation (FedAvg, with and without DP-SGD) vs the centralised prototype.

The 590 held-out ADNI patients of scripts/train_unified_model.py are removed first; the rest are split into the
three federation nodes by ADNI site (app/ml/data/adni.py) and trained with run_federation(task="unified"). Each
federated model is then scored on the same held-out patients, in the same three input situations, as the
centralised one, so the numbers compare directly. Writes docs/reports/Unified_Federated_vs_Centralised.md.

usage: python scripts/compare_unified_federated.py ADNI_TABLES_DIR [--longitudinal]
  --longitudinal  also train on later visits (landmark rows, app/ml/data/longitudinal.py); held-out patients'
                  later visits stay out of training
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "scripts"))
from ml.data.adni import assign_nodes, build_baseline_cohort, to_site_records  # noqa: E402
from ml.data.cohort import MODEL_FEATURES  # noqa: E402
from ml.evaluation import calibration as calib  # noqa: E402
from ml.federated.federation import FederationConfig, run_federation  # noqa: E402
from train_unified_model import SCENARIOS, STAGES, hide, risk_scores, stage_scores  # noqa: E402

warnings.filterwarnings("ignore")


def heldout_mask(stage):
    """The prototype's split: 20 % of each stage, numpy default_rng(0) (scripts/train_unified_model.py)."""
    rng = np.random.default_rng(0)
    test = np.zeros(len(stage), bool)
    for s in range(3):
        i = rng.permutation(np.where(stage == s)[0])
        test[i[:int(len(i) * 0.2)]] = True
    return test


def score(outcome, cohort, nodes, risk, mci):
    """The federated model on the held-out patients: each patient is transformed with its own node's parameters."""
    model, report = outcome.model, outcome.report
    pre = outcome.nodes[0].preprocessor
    model.eval()
    out = {}
    for scen, hidden in SCENARIOS.items():
        logits = np.zeros((len(cohort), 5))
        for node in set(nodes):
            rows = np.where(nodes == node)[0]
            x, _ = pre.transform(cohort.iloc[rows], node)
            with torch.no_grad():
                logits[rows] = model(torch.from_numpy(hide(x, hidden, len(MODEL_FEATURES)))).numpy()
        stage_p = calib.apply(logits, report["calibration"])
        risk_p = calib.apply_risk(logits, report["calibration"])
        y = cohort.diagnosis.map(STAGES.index).to_numpy()
        out[scen] = {"stage": stage_scores(y, stage_p),
                     "risk_12m_mci": risk_scores(risk[mci, 0], risk_p[mci, 0], 0.5),
                     "risk_24m_mci": risk_scores(risk[mci, 1], risk_p[mci, 1], report["decision_threshold"])}
    return out


def candidates(train_records):
    """DP-SGD settings to try, keeping only those whose epsilon is <= 5 at every hospital (computed before training)."""
    import math
    from itertools import product

    from ml.federated.federation import SiteNode
    from ml.federated.privacy import dp_sgd_epsilon

    n = [len(SiteNode(s, r, "unified").train_df) for s, r in train_records.items()]
    out = {}
    for hidden, (sigma, rounds, epochs), lr in product(([256, 128], [64, 32]), ((2.5, 30, 2), (1.5, 20, 1), (2.0, 30, 1)),
                                                       (0.05, 0.1)):
        eps = max(dp_sgd_epsilon(16 / k, sigma, rounds * epochs * math.ceil(k / 16), 1e-5) for k in n)
        if eps <= 5:
            out[f"DP-SGD width {hidden[0]}/{hidden[1]}, noise {sigma}, {rounds} rounds x {epochs} epochs, lr {lr}"] =                 FederationConfig(task="unified", hidden=hidden, noise_multiplier=sigma, rounds=rounds,
                                 local_epochs=epochs, learning_rate=lr)
    return out


def main(adni_dir, longitudinal=False):
    baseline = build_baseline_cohort(adni_dir)
    full = baseline[baseline.diagnosis.isin(STAGES)].reset_index(drop=True)
    stage = full.diagnosis.map(STAGES.index).to_numpy()
    test = heldout_mask(stage)
    held = full[test].reset_index(drop=True)
    nodes = assign_nodes(full)[test].to_numpy()
    risk = held[["converted_12m", "converted_24m"]].to_numpy(float)
    mci = (held.diagnosis == "MCI").to_numpy()
    train_records = to_site_records(full[~test].reset_index(drop=True))
    if longitudinal:  # later visits of the training patients only; held-out patients stay out entirely
        import pandas as pd
        from ml.data.longitudinal import build_followup_cohort
        later = build_followup_cohort(adni_dir, baseline)
        later = later[later.diagnosis.isin(STAGES) & ~later.ptid.isin(set(held.ptid))].reset_index(drop=True)
        extra = to_site_records(later)
        train_records = {k: pd.concat([v, extra.get(k)], ignore_index=True) for k, v in train_records.items()}
        print({k: len(v) for k, v in train_records.items()}, "training rows with later visits", flush=True)

    central = json.loads((ROOT / "models" / "unified" / "summary.json").read_text())["scenarios"]
    results = {"centralised (prototype, no privacy noise)": {
        s: v["**single network, 5-seed ensemble**"] for s, v in central.items()}}
    no_dp = "federated FedAvg, no privacy noise"
    print(f"training: {no_dp}", flush=True)
    outcome = run_federation(FederationConfig(task="unified", rounds=30, local_epochs=2, dp_enabled=False),
                             train_records, compare_local_only=False)
    results[no_dp] = score(outcome, held, nodes, risk, mci)

    # DP-SGD: every candidate within the budget is trained; the one with the best validation score is reported
    sweep = []
    # with later visits only the platform's default DP setting is trained (chosen by the baseline sweep)
    tried = ({"DP-SGD platform default for the unified network (federation.TASK_DEFAULTS)": FederationConfig.for_task("unified")}
             if longitudinal else candidates(train_records))
    for name, cfg in tried.items():
        print(f"training: {name}", flush=True)
        outcome = run_federation(cfg, train_records, compare_local_only=False)
        val = outcome.report["validation"]
        eps = max(v["epsilon"] for v in outcome.report["sites"].values())
        sweep.append((val["balanced_accuracy"] + val["risk24_roc_auc"], name, val, eps, outcome))
        print(f"  validation balanced acc {val['balanced_accuracy']:.3f}, 24-month AUC {val['risk24_roc_auc']:.3f}, "
              f"max epsilon {eps:.2f}", flush=True)
    best = max(sweep, key=lambda r: r[0])
    chosen = f"federated FedAvg + DP-SGD (chosen: {best[1]})"
    results[chosen] = score(best[4], held, nodes, risk, mci)

    tag = " (+ later visits)" if longitudinal else ""
    lines = [f"# Unified network: federated{tag} vs centralised\n",
             f"Same {int(test.sum())} held-out ADNI patients for every row. Federated models are trained on the other "
             f"patients, split into three hospital nodes by ADNI site; each hospital keeps 20 % of its own patients "
             f"as its test set and 15 % for validation, so federated models see fewer training patients than the "
             f"centralised one. Every federated run hides random groups of tests during local training.\n",
             "## Privacy setting chosen on the hospitals' validation patients\n",
             "Candidates are the DP-SGD settings whose privacy budget is epsilon <= 5 at every hospital (delta 1e-5, "
             "clip 2.0, batch 16). Score = validation balanced accuracy + validation 24-month risk AUC; the held-out "
             "patients play no part in the choice.\n",
             "| setting | validation balanced acc | validation 24-month AUC | largest epsilon |\n|---|---|---|---|"]
    for _, name, val, eps, _ in sorted(sweep, key=lambda r: -r[0]):
        lines.append(f"| {name}{' (chosen)' if name == best[1] else ''} | {val['balanced_accuracy']:.3f} "
                     f"| {val['risk24_roc_auc']:.3f} | {eps:.2f} |")
    for scen in SCENARIOS:
        lines.append(f"\n## Held-out patients, {scen}\n")
        lines.append("| training | stage accuracy | stage balanced acc | stage AUC | 12-month risk AUC (MCI) "
                     "| 24-month risk AUC (MCI) | 24-month balanced acc |\n|---|---|---|---|---|---|---|")
        for name, r in results.items():
            r = r[scen]
            lines.append(f"| {name} | {r['stage']['accuracy']:.3f} | {r['stage']['balanced_accuracy']:.3f} "
                         f"| {r['stage']['auc']:.3f} | {r['risk_12m_mci']['auc']:.3f} | {r['risk_24m_mci']['auc']:.3f} "
                         f"| {r['risk_24m_mci']['balanced_accuracy']:.3f} |")
    lines.append("\nThe centralised 24-month balanced accuracy uses a Youden threshold; the federated rows use the "
                 "federation's own threshold (lowest risk with pooled validation specificity >= 0.70).")
    name = "Unified_Federated_vs_Centralised" + ("_Longitudinal" if longitudinal else "")
    (ROOT / "docs" / "reports" / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1], "--longitudinal" in sys.argv)
