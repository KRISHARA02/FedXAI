"""Measure every clinical-model value the paper tables need, on the ADNI site split (data/sites/).

    python -m scripts.measure_paper_values --seeds 10 --first-seed 10

Writes experiments/paper_values.json:
  progression[dp|nodp][algorithm]   consortium test metrics, mean over seeds (FedAvg ... FedXAI-Adaptive)
  staging[dp]                       CN/MCI/AD balanced accuracy, macro-F1, macro AUROC
  shap[dp|nodp]                     SHAP importance rank correlation between training runs and between sites
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from ml.data.cohort import SITES, load_site_records
from ml.evaluation import calibration as calib
from ml.explainability.shapley import shapley_values
from ml.federated.federation import FederationConfig, run_federation

OUT = Path(__file__).resolve().parents[1] / "experiments" / "paper_values.json"
ALGORITHMS = ["fedavg", "fedprox", "scaffold", "fedprox_scaffold", "adaptive"]


def binary_summary(cons, sites):
    """Pooled confusion counts at the validation-chosen threshold -> F1, macro-F1, balanced accuracy."""
    rec, spec = cons["recall_at_threshold"], cons["specificity_at_threshold"]
    pos = sum(m["positives"] for m in sites.values()); neg = sum(m["n"] - m["positives"] for m in sites.values())
    tp, fn, tn = rec * pos, (1 - rec) * pos, spec * neg
    fp = neg - tn
    f1_pos = 2 * tp / (2 * tp + fp + fn)
    f1_neg = 2 * tn / (2 * tn + fn + fp)
    return {"auroc": cons["roc_auc"], "auprc": cons["pr_auc"], "sensitivity": rec, "specificity": spec,
            "f1": f1_pos, "macro_f1": (f1_pos + f1_neg) / 2, "balanced_accuracy": (rec + spec) / 2,
            "brier": cons["brier"], "epsilon": max(m["epsilon"] or 0 for m in sites.values())}


def mean(dicts):
    return {k: float(np.mean([d[k] for d in dicts])) for k in dicts[0]} | \
           {f"{k}_std": float(np.std([d[k] for d in dicts])) for k in dicts[0]}


def shap_importance(outcome, orderings):
    """Mean |SHAP| per measurement, per site, over that site's test patients."""
    import torch
    model, cal = outcome.model.eval(), outcome.report["calibration"]
    pre = outcome.nodes[0].preprocessor
    groups = [pre.input_columns(f) for f in pre.features]
    reference = pre.reference_input()

    def predict(rows):
        with torch.no_grad():
            logits = model(torch.from_numpy(np.asarray(rows, dtype=np.float32))).numpy()
        return calib.apply(logits, cal)[:, 1]

    per_site = {}
    for node in outcome.nodes:
        x, _ = pre.transform(node.test_df, node.site_id)
        per_site[node.site_id] = np.abs([shapley_values(predict, row, reference, groups, num_orderings=orderings)
                                         for row in x]).mean(axis=0)
    return per_site


def rho(pairs):
    return float(np.mean([spearmanr(a, b).correlation for a, b in pairs]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--first-seed", type=int, default=10)
    ap.add_argument("--shap-seeds", type=int, default=5)
    ap.add_argument("--orderings", type=int, default=64)
    a = ap.parse_args()
    seeds = range(a.first_seed, a.first_seed + a.seeds)
    records = {s.site_id: load_site_records(s.site_id) for s in SITES}
    out = {"seeds": list(seeds), "progression": {}, "staging": {}, "shap": {}}

    for dp in (True, False):
        key = "dp" if dp else "nodp"
        out["progression"][key] = {}
        for algo in ALGORITHMS:
            runs = []
            for seed in seeds:
                rep = run_federation(FederationConfig(algorithm=algo, seed=seed, dp_enabled=dp), records,
                                     compare_local_only=False).report
                runs.append(binary_summary(rep["consortium"], rep["sites"]))
            out["progression"][key][algo] = mean(runs)
            print(key, algo, {k: round(v, 3) for k, v in out["progression"][key][algo].items() if not k.endswith("_std")}, flush=True)
            OUT.write_text(json.dumps(out, indent=1))

    runs = []
    for seed in list(seeds)[:5]:
        rep = run_federation(FederationConfig(task="staging", seed=seed), records, compare_local_only=False).report
        c = rep["consortium"]
        runs.append({"balanced_accuracy": c["balanced_accuracy"], "macro_f1": c["macro_f1"], "auroc": c["roc_auc"],
                     "epsilon": max(m["epsilon"] for m in rep["sites"].values())})
    out["staging"]["dp"] = mean(runs)
    print("staging", out["staging"], flush=True)
    OUT.write_text(json.dumps(out, indent=1))

    for dp in (True, False):
        per_seed = []
        for seed in list(seeds)[:a.shap_seeds]:
            outcome = run_federation(FederationConfig(seed=seed, dp_enabled=dp), records, compare_local_only=False)
            per_seed.append(shap_importance(outcome, a.orderings))
        overall = [np.mean(list(s.values()), axis=0) for s in per_seed]
        out["shap"]["dp" if dp else "nodp"] = {
            "between_runs": rho(itertools.combinations(overall, 2)),
            "between_sites": rho([p for s in per_seed for p in itertools.combinations(s.values(), 2)]),
        }
        print("shap", out["shap"], flush=True)
        OUT.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
