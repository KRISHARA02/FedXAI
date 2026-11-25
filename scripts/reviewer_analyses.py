"""Analyses requested in peer review, on whatever site records are in DATA_DIR/sites/.

With no ADNI files there, load_site_records() generates the synthetic "sites" cohort (900 / 600 / 300); after
`python -m scripts.build_adni_cohort` the same commands run on the three ADNI nodes.

    python scripts/reviewer_analyses.py dp_sweep   --seeds 5    two-head network, stage vs risk as DP noise grows,
                                                                 and the same without the smallest hospital
    python scripts/reviewer_analyses.py shap_sweep --seeds 10   SHAP ranking stability at several noise levels
    python scripts/reviewer_analyses.py cost       --seeds 3    bytes per round and training time per round
    python scripts/reviewer_analyses.py loho       --seeds 5    leave-one-hospital-out: train on two hospitals,
                                                                 test on the third (never harmonised, never seen)
    python scripts/reviewer_analyses.py all

Writes experiments/reviewer/<analysis>.json (mean, sd and per-seed values).
"""

import argparse
import itertools
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
from ml.data.cohort import DIAGNOSES, SITES, load_site_records  # noqa: E402
from ml.evaluation import calibration as calib  # noqa: E402
from ml.explainability.shapley import shapley_values  # noqa: E402
from ml.federated.federation import FederationConfig, run_federation  # noqa: E402

warnings.filterwarnings("ignore")
NO_DP = None


def cfg(task, seed, sigma, **kw):
    extra = {"dp_enabled": False} if sigma is NO_DP else {"dp_enabled": True, "noise_multiplier": sigma}
    return FederationConfig.for_task(task, seed=seed, **extra, **kw)


def summarise(runs):
    keys = runs[0].keys()
    return {k: {"mean": float(np.mean([r[k] for r in runs])), "sd": float(np.std([r[k] for r in runs], ddof=1))
                if len(runs) > 1 else 0.0, "runs": [r[k] for r in runs]} for k in keys}


def max_eps(report):
    eps = [m.get("epsilon") for m in report["sites"].values()]
    return float(max(e for e in eps if e is not None)) if any(e is not None for e in eps) else float("inf")


def score_unified(outcome, df, site_id):
    """Stage balanced accuracy / macro AUC and MCI 24-month risk AUC of a two-head model on one site's rows."""
    pre, rep = outcome.nodes[0].preprocessor, outcome.report
    x, _ = pre.transform(df, site_id)  # a site the federation has never seen is ICV-adjusted only
    outcome.model.eval()
    with torch.no_grad():
        logits = outcome.model(torch.from_numpy(x)).numpy()
    stage_p = calib.apply(logits, rep["calibration"])
    risk_p = calib.apply_risk(logits, rep["calibration"])
    y = df["diagnosis"].map(DIAGNOSES.index).to_numpy()
    mci = (df["diagnosis"] == "MCI").to_numpy() & df["converted_24m"].notna().to_numpy()
    r24 = df["converted_24m"].to_numpy()
    return {"stage_bal_acc": balanced_accuracy_score(y, stage_p.argmax(1)),
            "stage_auc": roc_auc_score(y, stage_p, multi_class="ovr", average="macro"),
            "risk24_auc": roc_auc_score(r24[mci].astype(int), risk_p[mci, 1])}


# --------------------------------------------------------------------------------------- DP degradation, stage vs risk
def dp_sweep(records, seeds, out):
    sigmas = [NO_DP, 0.5, 1.0, 1.5, 2.0, 3.0]
    smallest = min(records, key=lambda s: len(records[s]))
    res = {"sigmas": ["none" if s is None else s for s in sigmas], "all_sites": {}, "without_smallest": {},
           "smallest_site": smallest}
    for label, recs in (("all_sites", records), ("without_smallest", {k: v for k, v in records.items() if k != smallest})):
        for sigma in sigmas if label == "all_sites" else [NO_DP, 2.0]:
            runs = []
            for seed in seeds:
                rep = run_federation(cfg("unified", seed, sigma, site_ids=list(recs)), recs, compare_local_only=False).report
                c = rep["consortium"]
                row = {"stage_bal_acc": c["balanced_accuracy"], "stage_auc": c["roc_auc"],
                       "risk24_auc": c["risk24_roc_auc"], "risk12_auc": c["risk12_roc_auc"], "epsilon": max_eps(rep)}
                for s, m in rep["sites"].items():
                    row[f"bal_acc_{s}"] = m.get("balanced_accuracy", float("nan"))
                runs.append(row)
            key = "none" if sigma is None else str(sigma)
            res[label][key] = summarise(runs)
            print(label, key, {k: round(v["mean"], 3) for k, v in res[label][key].items()}, flush=True)
            (out / "dp_sweep.json").write_text(json.dumps(res, indent=1))
    model = run_federation(cfg("unified", seeds[0], NO_DP, rounds=1), records, compare_local_only=False).model
    n_par = sum(p.numel() for p in model.parameters())
    res["noise_to_signal"] = {"parameters": n_par, "clip": 2.0, "batch": 16,
                              "noise_norm_per_step_at_sigma2": 2.0 * 2.0 / 16 * float(np.sqrt(n_par)),
                              "max_clipped_mean_grad_norm": 2.0}
    (out / "dp_sweep.json").write_text(json.dumps(res, indent=1))


# --------------------------------------------------------------------------------------- SHAP stability under DP
def shap_importance(outcome, orderings):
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
    return per_site, list(pre.features)


def rho(a, b):
    return float(spearmanr(a, b).correlation)


def top_k(v, k=5):
    return set(np.argsort(-np.asarray(v))[:k])


def shap_sweep(records, seeds, out, orderings=64):
    sigmas = [NO_DP, 0.8, 1.2, 1.8, 3.0]
    raw, names = {}, None
    for sigma in sigmas:
        key = "none" if sigma is None else str(sigma)
        raw[key] = []
        for seed in seeds:
            outcome = run_federation(cfg("progression", seed, sigma), records, compare_local_only=False)
            per_site, names = shap_importance(outcome, orderings)
            raw[key].append({"per_site": {s: v.tolist() for s, v in per_site.items()},
                             "pr_auc": outcome.report["consortium"]["pr_auc"], "epsilon": max_eps(outcome.report)})
        print("shap", key, "done", flush=True)
    overall = {k: [np.mean(list(r["per_site"].values()), axis=0) for r in v] for k, v in raw.items()}
    nodp = overall["none"]
    half = len(seeds) // 2
    res = {"features": names, "orderings": orderings, "seeds": list(seeds), "by_sigma": {}}
    for key, runs in overall.items():
        sites = [list(map(np.asarray, r["per_site"].values())) for r in raw[key]]
        if key == "none":  # each run against the mean of the other no-DP runs
            to_ref = [rho(r, np.mean([o for j, o in enumerate(nodp) if j != i], axis=0)) for i, r in enumerate(runs)]
            top = [len(top_k(r) & top_k(np.mean([o for j, o in enumerate(nodp) if j != i], axis=0))) / 5
                   for i, r in enumerate(runs)]
        else:
            ref = np.mean(nodp, axis=0)
            to_ref = [rho(r, ref) for r in runs]
            top = [len(top_k(r) & top_k(ref)) / 5 for r in runs]
        res["by_sigma"][key] = {
            "epsilon": float(np.mean([r["epsilon"] for r in raw[key]])),
            "pr_auc": float(np.mean([r["pr_auc"] for r in raw[key]])),
            "between_runs_rho": float(np.mean([rho(a, b) for a, b in itertools.combinations(runs, 2)])),
            "between_sites_rho": float(np.mean([rho(a, b) for s in sites for a, b in itertools.combinations(s, 2)])),
            "rho_to_noDP_consensus": float(np.mean(to_ref)), "rho_to_noDP_consensus_sd": float(np.std(to_ref, ddof=1)),
            "top5_overlap_with_noDP": float(np.mean(top)),
            # two independent 5-run averages: how reproducible an averaged ranking is
            "averaged_half_vs_half_rho": rho(np.mean(runs[:half], axis=0), np.mean(runs[half:], axis=0)),
            "averaged_rho_to_noDP_consensus": rho(np.mean(runs, axis=0), np.mean(nodp, axis=0)),
            "top5_features": [names[i] for i in np.argsort(-np.mean(runs, axis=0))[:5]],
        }
        print("shap", key, {k: v for k, v in res["by_sigma"][key].items() if k != "top5_features"}, flush=True)
    (out / "shap_sweep.json").write_text(json.dumps(res, indent=1))


# --------------------------------------------------------------------------------------- compute and communication
def cost(records, seeds, out):
    res = {}
    for task, algo, sigma in itertools.product(("progression", "unified"), ("fedavg", "scaffold"), (NO_DP, 2.0)):
        runs = []
        for seed in seeds:
            t0 = time.perf_counter()
            outcome = run_federation(cfg(task, seed, sigma, algorithm=algo), records, compare_local_only=False)
            wall = time.perf_counter() - t0
            rounds = outcome.report["rounds"]
            runs.append({"rounds": len(rounds),
                         "upload_kB_per_round": np.mean([r["communication_bytes"]["upload"] for r in rounds]) / 1e3,
                         "download_kB_per_round": np.mean([r["communication_bytes"]["download"] for r in rounds]) / 1e3,
                         "total_MB": sum(r["communication_bytes"]["upload"] + r["communication_bytes"]["download"]
                                         for r in rounds) / 1e6,
                         "local_train_s_per_round": np.mean([r["train_seconds"] for r in rounds]),
                         "wall_s_total": wall,
                         "parameters": sum(p.numel() for p in outcome.model.parameters())})
        key = f"{task}/{algo}/{'noDP' if sigma is None else 'DP'}"
        res[key] = summarise(runs)
        print(key, {k: round(v["mean"], 3) for k, v in res[key].items()}, flush=True)
    res["machine"] = {"torch": torch.__version__, "threads": torch.get_num_threads(), "device": "cpu"}
    (out / "cost.json").write_text(json.dumps(res, indent=1, default=float))


# --------------------------------------------------------------------------------------- leave one hospital out
def loho(records, seeds, out):
    res = {}
    for held in records:
        train = {k: v for k, v in records.items() if k != held}
        for sigma in (NO_DP, 2.0):
            inside, outside = [], []
            for seed in seeds:
                full = run_federation(cfg("unified", seed, sigma), records, compare_local_only=False)
                test_df = next(n for n in full.nodes if n.site_id == held).test_df
                inside.append(score_unified(full, test_df, held))
                without = run_federation(cfg("unified", seed, sigma, site_ids=list(train)), train, compare_local_only=False)
                outside.append(score_unified(without, test_df, held))
            key = f"{held}/{'noDP' if sigma is None else 'DP sigma 2.0'}"
            res[key] = {"in_federation": summarise(inside), "unseen_hospital": summarise(outside), "n_test": len(test_df)}
            for m in inside[0]:
                d = [o[m] - i[m] for i, o in zip(inside, outside)]
                res[key][f"delta_{m}"] = {"mean": float(np.mean(d)), "sd": float(np.std(d, ddof=1)),
                                          "wilcoxon_p": float(wilcoxon(d).pvalue) if len(d) >= 5 and any(d) else None}
            print(key, {m: (round(res[key]["in_federation"][m]["mean"], 3), round(res[key]["unseen_hospital"][m]["mean"], 3))
                        for m in inside[0]}, flush=True)
            (out / "loho.json").write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("analysis", choices=["dp_sweep", "shap_sweep", "cost", "loho", "all"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--first-seed", type=int, default=10)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default=str(ROOT / "experiments" / "reviewer"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    seeds = list(range(a.first_seed, a.first_seed + a.seeds))
    records = {s.site_id: load_site_records(s.site_id, a.data_dir) for s in SITES}
    print({k: len(v) for k, v in records.items()}, flush=True)
    for name in (["dp_sweep", "shap_sweep", "cost", "loho"] if a.analysis == "all" else [a.analysis]):
        globals()[name](records, seeds, out)


if __name__ == "__main__":
    main()
