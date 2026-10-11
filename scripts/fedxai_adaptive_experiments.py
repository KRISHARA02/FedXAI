"""FedXAI-Adaptive experiments: controlled heterogeneity x algorithms, ablations, DP sweep.

See docs/algorithms/FedXAI_Adaptive.md. Every run uses the same seeds, model, optimiser, learning rate,
batch size, rounds, local epochs and splits; only the algorithm (or one controller setting) changes.

    python -m scripts.fedxai_adaptive_experiments main      --seeds 5   # phase 3/4/14 table, no DP
    python -m scripts.fedxai_adaptive_experiments ablation  --seeds 5   # phase 15
    python -m scripts.fedxai_adaptive_experiments dp        --seeds 5   # phase 13
    python -m scripts.fedxai_adaptive_experiments signals               # phase 5/6: do the signals track heterogeneity?

Writes experiments/fedxai_adaptive/<cmd>.json (every round of every run) and <cmd>.md (the tables).
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from ml.data.cohort import SITES, generate_site_cohort
from ml.federated.federation import FederationConfig, run_federation

OUT = Path(__file__).resolve().parents[1] / "experiments" / "fedxai_adaptive"
A, B, C = SITES
_MISSING = A.missing_rates
_NO_BIAS = {"hippocampus": 1.0, "entorhinal": 1.0, "ventricles": 1.0, "whole_brain": 1.0}


def _bias(h, e, v, w):
    return {"hippocampus": h, "entorhinal": e, "ventricles": v, "whole_brain": w}


def _same(n):
    return [replace(s, num_subjects=n, diagnosis_mix=(0.30, 0.50, 0.20), education_mean=14.0, volume_bias=_NO_BIAS,
                    missing_rates=_MISSING) for s in SITES]


def _strong(sizes):
    return [
        replace(A, num_subjects=sizes[0], diagnosis_mix=(0.55, 0.40, 0.05), education_mean=17.0, age_mean=66.0,
                conversion_shift=-0.8, volume_bias=_bias(1.12, 1.10, 0.85, 1.05),
                missing_rates={"moca": 0.05, "ravlt": 0.05, "csf": 0.30, "plasma": 0.50, "mri": 0.02}),
        replace(B, num_subjects=sizes[1], diagnosis_mix=(0.20, 0.50, 0.30), education_mean=13.0, age_mean=74.0,
                conversion_shift=0.0, volume_bias=_bias(1.0, 1.0, 1.0, 1.0),
                missing_rates={"moca": 0.35, "ravlt": 0.20, "csf": 0.60, "plasma": 0.85, "mri": 0.10}),
        replace(C, num_subjects=sizes[2], diagnosis_mix=(0.10, 0.55, 0.35), education_mean=8.0, age_mean=81.0,
                conversion_shift=0.8, volume_bias=_bias(0.85, 0.88, 1.20, 0.94),
                missing_rates={"moca": 0.70, "ravlt": 0.55, "csf": 0.85, "plasma": 0.97, "mri": 0.30}),
    ]


# Phase 2: A ~ B ~ C | somewhat different | substantially different | quantity skew | strong + quantity skew
SETTINGS = {
    "iid": _same(600),
    "moderate": [
        replace(A, num_subjects=600, diagnosis_mix=(0.35, 0.50, 0.15), education_mean=15.0, age_mean=71.0,
                conversion_shift=-0.3, volume_bias=_bias(1.04, 1.03, 0.95, 1.02)),
        replace(B, num_subjects=600, diagnosis_mix=(0.30, 0.50, 0.20), education_mean=13.5, age_mean=73.0,
                volume_bias=_NO_BIAS),
        replace(C, num_subjects=600, diagnosis_mix=(0.25, 0.50, 0.25), education_mean=12.0, age_mean=75.0,
                conversion_shift=0.3, volume_bias=_bias(0.96, 0.97, 1.06, 0.98)),
    ],
    "strong": _strong((600, 600, 600)),
    "quantity": [replace(s, num_subjects=n) for s, n in zip(_same(0), (1000, 500, 200))],
    "severe": _strong((1000, 500, 200)),
}

MAIN = ["fedavg", "fedprox", "scaffold", "fedprox_scaffold", "adaptive"]
# Phase 15: each row changes one thing relative to the full model ("adaptive")
ABLATION = {
    "A  FedAvg": dict(algorithm="fedavg"),
    "B  FedProx + adaptive mu": dict(algorithm="adaptive_prox"),
    "C  FedProx (fixed mu)": dict(algorithm="fedprox"),
    "D  FedProx + SCAFFOLD (fixed mu)": dict(algorithm="fedprox_scaffold"),
    "E  full FedXAI-Adaptive": dict(algorithm="adaptive"),
    "E - drift signal": dict(algorithm="adaptive", adaptive_alpha=0.0),
    "E - heterogeneity signal": dict(algorithm="adaptive", adaptive_beta=0.0),
    "E - direction signal": dict(algorithm="adaptive", adaptive_gamma=0.0),
    "E - smoothing": dict(algorithm="adaptive", adaptive_lambda=1.0),
    "E with fixed mu = mu_max": dict(algorithm="fedprox_scaffold", fixed_mu_max=True),
}
DP_NOISE = [None, 0.8, 1.2, 1.8, 3.0]  # None = no DP


def records_for(setting, seed):
    return {s.site_id: generate_site_cohort(s, seed=seed) for s in SETTINGS[setting]}


def summarise(report):
    """One run -> the phase 14 measures."""
    rounds, sites, cons = report["rounds"], report["sites"], report["consortium"]
    head = [r["consortium"]["pr_auc"] for r in rounds]
    final = head[-1]
    converge = next((r["round"] for r, h in zip(rounds, head) if h >= final - 0.01), len(rounds))
    pr = [m["pr_auc"] for m in sites.values() if "pr_auc" in m]
    sig = [s["signals"] for r in rounds for s in r["sites"] if "signals" in s]
    eps = [m["epsilon"] for m in sites.values() if m.get("epsilon") is not None]
    return {
        "auroc": cons["roc_auc"], "auprc": cons["pr_auc"], "sensitivity": cons["recall_at_threshold"],
        "specificity": cons["specificity_at_threshold"], "brier": cons["brier"],
        "f1": _f1(cons["recall_at_threshold"], cons["specificity_at_threshold"], sites),
        "worst_site_auprc": min(pr), "site_std_auprc": float(np.std(pr)), "convergence_round": converge,
        "client_drift": float(np.mean([s["drift"] for s in sig])) if sig else None,
        "mean_mu": float(np.mean([s["mu_used"] for s in sig])) if sig and report["config"]["algorithm"] in ("adaptive", "adaptive_prox") else None,
        "comm_mb": sum(r["communication_bytes"]["upload"] + r["communication_bytes"]["download"] for r in rounds) / 1e6,
        "train_seconds": sum(r["train_seconds"] for r in rounds),
        "epsilon": max(eps) if eps else None,
    }


def _f1(recall, spec, sites):
    """Consortium F1 at the chosen threshold, from pooled recall/specificity and the test positives."""
    if recall is None or spec is None:
        return None
    pos = sum(m["positives"] for m in sites.values()); neg = sum(m["n"] - m["positives"] for m in sites.values())
    tp, fp = recall * pos, (1 - spec) * neg
    return float(2 * tp / (2 * tp + fp + (pos - tp))) if tp else 0.0


BASE = {}  # shared settings from the command line (local epochs, mu range, fixed mu)


def run(setting, seed, rounds, **cfg):
    cfg = dict(cfg)
    if cfg.pop("fixed_mu_max", False):
        cfg["fedprox_mu"] = BASE.get("mu_max", 0.1)
    c = FederationConfig(seed=seed, rounds=rounds, **{"dp_enabled": False, **BASE, **cfg})
    rep = run_federation(c, records_for(setting, seed), compare_local_only=False).report
    return {"setting": setting, "seed": seed, "config": cfg, "summary": summarise(rep), "rounds": rep["rounds"]}


def table(runs, rows, row_key, cols, metric, fmt="{:.3f}"):
    lines = [f"| {'':<32} | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for row in rows:
        cells = []
        for col in cols:
            v = [r["summary"][metric] for r in runs if row_key(r) == row and r["setting"] == col and r["summary"][metric] is not None]
            cells.append(f"{fmt.format(np.mean(v))} ± {fmt.format(np.std(v))}" if v else "-")
        lines.append(f"| {row:<32} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def paired(runs, a_key, b_key, setting, metric="auprc"):
    a = {r["seed"]: r["summary"][metric] for r in runs if a_key(r) and r["setting"] == setting}
    b = {r["seed"]: r["summary"][metric] for r in runs if b_key(r) and r["setting"] == setting}
    d = np.array([a[s] - b[s] for s in a if s in b])
    if not len(d):
        return "-"
    from scipy.stats import wilcoxon
    p = wilcoxon(d).pvalue if np.any(d != 0) and len(d) >= 5 else float("nan")
    return f"{d.mean():+.4f} (better in {(d > 0).sum()}/{len(d)}, p={p:.3f})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["main", "ablation", "dp", "signals"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--settings", default=",".join(SETTINGS))
    ap.add_argument("--local-epochs", type=int, default=1)
    ap.add_argument("--mu-min", type=float, default=0.001)
    ap.add_argument("--mu-max", type=float, default=0.1)
    ap.add_argument("--fedprox-mu", type=float, default=0.01, help="fixed mu of fedprox / fedprox_scaffold")
    ap.add_argument("--tag", default="", help="suffix for the output files")
    a = ap.parse_args()
    BASE.update(local_epochs=a.local_epochs, mu_min=a.mu_min, mu_max=a.mu_max, fedprox_mu=a.fedprox_mu)
    seeds, settings = list(range(a.seeds)), a.settings.split(",")
    OUT.mkdir(parents=True, exist_ok=True)
    runs, md = [], [f"# FedXAI-Adaptive: {a.cmd}\n", f"seeds {seeds[0]}-{seeds[-1]}, {a.rounds} rounds, progression task, "
                    "consortium metrics on test patients (mean ± std over seeds).\n", f"settings: {BASE}\n"]

    if a.cmd in ("main", "signals"):
        algos = MAIN if a.cmd == "main" else ["adaptive"]
        for setting in settings:
            for algo in algos:
                for seed in seeds:
                    runs.append(run(setting, seed, a.rounds, algorithm=algo))
                print(f"{setting} {algo} done", flush=True)
        key = lambda r: r["config"]["algorithm"]  # noqa: E731
        if a.cmd == "main":
            for metric in ("auprc", "auroc", "sensitivity", "specificity", "f1", "brier", "worst_site_auprc",
                           "site_std_auprc", "convergence_round", "client_drift", "comm_mb", "train_seconds"):
                md += [f"\n## {metric}\n", table(runs, algos, key, settings, metric)]
            md.append("\n## paired AUPRC difference: FedXAI-Adaptive minus each baseline\n")
            md += [f"- {b} — " + ", ".join(f"{s}: {paired(runs, lambda r: key(r) == 'adaptive', lambda r, b=b: key(r) == b, s)}"
                                           for s in settings) for b in MAIN[:-1]]
        else:
            md.append("\n## mean per-site signals over all rounds (adaptive runs)\n")
            md.append("| setting | site | drift D | heterogeneity H | direction C | Qbar (last) | mu (last) |\n|---|---|---|---|---|---|---|")
            for setting in settings:
                for site in [s.site_id for s in SITES]:
                    sig = [s["signals"] for r in runs if r["setting"] == setting for rd in r["rounds"] for s in rd["sites"] if s["site_id"] == site]
                    last = [r["rounds"][-1]["sites"] for r in runs if r["setting"] == setting]
                    lastsig = [s["signals"] for ls in last for s in ls if s["site_id"] == site]
                    md.append(f"| {setting} | {site} | {np.mean([s['drift'] for s in sig]):.3f} | {np.mean([s['heterogeneity'] for s in sig]):.4f} | "
                              f"{np.mean([s['direction'] for s in sig]):.3f} | {np.mean([s['q_bar'] for s in lastsig]):.3f} | "
                              f"{np.mean([s['mu_next'] for s in lastsig]):.4f} |")
    elif a.cmd == "ablation":
        for setting in settings:
            for name, cfg in ABLATION.items():
                for seed in seeds:
                    r = run(setting, seed, a.rounds, **cfg); r["variant"] = name; runs.append(r)
                print(f"{setting} {name} done", flush=True)
        key = lambda r: r["variant"]  # noqa: E731
        for metric in ("auprc", "worst_site_auprc", "auroc", "brier", "convergence_round", "mean_mu"):
            md += [f"\n## {metric}\n", table(runs, list(ABLATION), key, settings, metric)]
        md.append("\n## paired AUPRC difference: full model minus each variant\n")
        md += [f"- {v} — " + ", ".join(f"{s}: {paired(runs, lambda r: key(r) == 'E  full FedXAI-Adaptive', lambda r, v=v: key(r) == v, s)}"
                                       for s in settings) for v in ABLATION if v != "E  full FedXAI-Adaptive"]
    else:  # dp
        for setting in settings:
            for noise in DP_NOISE:
                cfg = dict(algorithm="adaptive") if noise is None else dict(algorithm="adaptive", dp_enabled=True, noise_multiplier=noise)
                for seed in seeds:
                    r = run(setting, seed, a.rounds, **cfg); r["variant"] = "no DP" if noise is None else f"noise {noise}"; runs.append(r)
                print(f"{setting} noise {noise} done", flush=True)
        key = lambda r: r["variant"]  # noqa: E731
        variants = ["no DP"] + [f"noise {n}" for n in DP_NOISE[1:]]
        for metric in ("auprc", "auroc", "worst_site_auprc", "epsilon"):
            md += [f"\n## {metric}\n", table(runs, variants, key, settings, metric, "{:.2f}" if metric == "epsilon" else "{:.3f}")]

    (OUT / f"{a.cmd}{a.tag}.json").write_text(json.dumps(runs, default=float))
    (OUT / f"{a.cmd}{a.tag}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
