"""One network for both clinical questions (prototype, centralised, real ADNI).

For one patient visit it returns, in a single forward pass:
  * stage: P(CN), P(MCI), P(AD)
  * risk:  P(converting to dementia within 12 months) and within 24 months (24-month risk >= 12-month risk
           by construction), for patients who are not demented yet.
Inputs are the platform's 27 clinical features (app/ml/data/cohort.py: demographics, cognitive tests, APOE,
CSF/plasma, MRI volumes and thickness) as [standardised value | missing flag], exactly the layout of
FeaturePreprocessor, so any subset of tests can be given. Training hides random groups of tests so the model
learns to answer from whatever a patient has.

Compared on the same held-out patients against: the same network trained separately per question (what the
platform does today, two models), and logistic regression.

usage: python scripts/train_unified_model.py ADNI_TABLES_DIR [--longitudinal]
  ADNI_TABLES_DIR  CSVs exported from ADNIMERGE2 with scripts/extract_adnimerge.py (see app/ml/data/adni.py)
  --longitudinal   also train on the later visits (m12, m24, ...) of the training patients
                   (app/ml/data/longitudinal.py build_followup_cohort); saves to models/unified_longitudinal/
"""
import json
import sys
import warnings
from datetime import date
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "scripts"))
from ml.data.adni import build_baseline_cohort, conversion_labels  # noqa: E402
from ml.data.cohort import FEATURE_BY_NAME, MODEL_FEATURES  # noqa: E402
from ml.data.preprocessing import FeaturePreprocessor  # noqa: E402
from train_oasis1_freesurfer import VERSION  # noqa: E402

warnings.filterwarnings("ignore")
OUT = ROOT / "models" / "unified"
STAGES = ["CN", "MCI", "AD"]
HORIZONS = [12, 24]
GROUPS = {g: [i for i, f in enumerate(MODEL_FEATURES) if FEATURE_BY_NAME[f].group == g]
          for g in ("Cognitive", "Genetics & fluid", "MRI volumetry", "MRI cortical thickness")}
SCENARIOS = {  # features hidden at test time
    "all tests": [],
    "without MMSE and CDR-SB (they define the ADNI diagnosis)": ["mmse", "cdr_sb"],
    "MRI + demographics only": [f for g in ("Cognitive", "Genetics & fluid") for f in
                                (MODEL_FEATURES[i] for i in GROUPS[g])],
}


class UnifiedNet(nn.Module):
    """Shared body; stage head (3 classes) and risk head (12- and 24-month conversion). No BatchNorm (DP-SGD)."""

    def __init__(self, n_in, hidden=(256, 128), dropout=0.3):  # width chosen on validation patients
        super().__init__()
        layers, w = [], n_in
        for h in hidden:
            layers += [nn.Linear(w, h), nn.ReLU(), nn.Dropout(dropout)]
            w = h
        self.body = nn.Sequential(*layers)
        self.stage = nn.Linear(w, len(STAGES))
        self.risk = nn.Linear(w, 2)

    def forward(self, x):
        h = self.body(x)
        r = self.risk(h)
        # 24-month logit = 12-month logit + a non-negative step: P(24 m) >= P(12 m) always
        return self.stage(h), torch.stack([r[:, 0], r[:, 0] + nn.functional.softplus(r[:, 1])], 1)


def hide(x, features, n):
    """Set the listed features to 'not measured': value 0, missing flag 1."""
    x = x.copy()
    for f in features:
        i = MODEL_FEATURES.index(f)
        x[:, i], x[:, n + i] = 0.0, 1.0
    return x


def train(X, stage, risk, tr, va, seed, w_stage=1.0, w_risk=1.0, epochs=400, patience=40):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(MODEL_FEATURES)
    model = UnifiedNet(X.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    cw = torch.tensor(len(tr) / (3 * np.bincount(stage[tr], minlength=3)), dtype=torch.float32)
    known = ~np.isnan(risk[tr])
    pw = torch.tensor((known.sum(0) - np.nansum(risk[tr], 0)) / np.nansum(risk[tr], 0), dtype=torch.float32)
    ce = nn.CrossEntropyLoss(weight=cw, reduction="sum")
    bce = nn.BCEWithLogitsLoss(pos_weight=pw, reduction="none")
    T = lambda a: torch.tensor(a, dtype=torch.float32)

    def loss_on(idx, x):
        s, r = model(T(x))
        y = risk[idx]
        m = T(~np.isnan(y))
        lr = (bce(r, T(np.nan_to_num(y))) * m).sum()
        return (w_stage * ce(s, torch.tensor(stage[idx])) + w_risk * lr) / len(idx)

    best, best_state, wait = np.inf, None, 0
    for _ in range(epochs):
        model.train()
        for b in np.array_split(rng.permutation(tr), max(1, len(tr) // 64)):
            x = X[b].copy()
            # hide random groups of tests for half the patients in the batch
            for j in np.where(rng.random(len(b)) < 0.5)[0]:
                for g in [g for g in GROUPS if rng.random() < 0.5]:
                    x[j, GROUPS[g]], x[j, [n + i for i in GROUPS[g]]] = 0.0, 1.0
            opt.zero_grad()
            loss_on(b, x).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = loss_on(va, X[va]).item()
        if v < best - 1e-4:
            best, best_state, wait = v, {k: t.clone() for k, t in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model


def predict(models, x):
    with torch.no_grad():
        outs = [m(torch.tensor(x, dtype=torch.float32)) for m in models]
    return (np.mean([o[0].softmax(1).numpy() for o in outs], 0),
            np.mean([torch.sigmoid(o[1]).numpy() for o in outs], 0))


def stage_scores(y, p):
    return {"accuracy": accuracy_score(y, p.argmax(1)), "balanced_accuracy": balanced_accuracy_score(y, p.argmax(1)),
            "auc": roc_auc_score(y, p, multi_class="ovr")}


def risk_scores(y, p, threshold):
    k = ~np.isnan(y)
    pred = p[k] >= threshold
    return {"auc": roc_auc_score(y[k], p[k]), "balanced_accuracy": balanced_accuracy_score(y[k], pred),
            "accuracy": accuracy_score(y[k], pred), "n": int(k.sum()), "converters": int(y[k].sum())}


def youden(y, p):
    k = ~np.isnan(y)
    fpr, tpr, thr = roc_curve(y[k], p[k])
    return float(thr[np.argmax(tpr - fpr)])


def main(adni_dir, longitudinal=False):
    baseline = build_baseline_cohort(adni_dir)
    cohort = baseline[baseline.diagnosis.isin(STAGES)].reset_index(drop=True)
    stage = cohort.diagnosis.map(STAGES.index).to_numpy()
    risk = np.column_stack([conversion_labels(adni_dir, cohort, m, stages=("CN", "MCI")).to_numpy(float)
                            for m in HORIZONS])
    mci = stage == 1

    # patient split: 20 % held out per stage, then 15 % of the rest for early stopping
    rng = np.random.default_rng(0)
    test = np.zeros(len(stage), bool)
    for s in range(3):
        i = rng.permutation(np.where(stage == s)[0])
        test[i[:int(len(i) * 0.2)]] = True
    dev = rng.permutation(np.where(~test)[0])
    va, tr, te = np.sort(dev[:int(len(dev) * 0.15)]), np.sort(dev[int(len(dev) * 0.15):]), np.where(test)[0]

    # preprocessing parameters from the training patients only (ICV adjustment, standardisation, missing flags)
    pp = FeaturePreprocessor({}, {}, {}, features=MODEL_FEATURES)
    h = pp.harmonise(cohort.iloc[tr], "pooled")
    pp.means = {f: float(np.nanmean(h[f])) for f in MODEL_FEATURES}
    pp.stds = {f: float(np.nanstd(h[f]) or 1.0) for f in MODEL_FEATURES}
    pp.missing_rates = {f: float(h[f].isna().mean()) for f in MODEL_FEATURES}
    X, _ = pp.transform(cohort, "pooled")
    n = len(MODEL_FEATURES)

    lines = []
    log = lambda s: (print(s, flush=True), lines.append(s))
    log(f"# Unified FedXAI model v{VERSION}: accuracy report\n\nTrained {date.today()} on real ADNI (ADNIMERGE2). "
        f"{len(stage)} patients at their baseline visit (CN {np.sum(stage == 0)}, MCI {np.sum(stage == 1)}, "
        f"AD {np.sum(stage == 2)}); {n} input features, any of which may be missing. Held-out: {len(te)} patients "
        f"never used for training, early stopping or thresholds. Conversion labels: dementia diagnosed at any visit "
        f"up to month 12 / 24; patients with shorter follow-up and no conversion are left out of that output.\n")
    for m, col in zip(HORIZONS, risk.T):
        log(f"- {m}-month label known for {np.sum(~np.isnan(col[mci]))} MCI patients "
            f"({int(np.nansum(col[mci]))} converted) and {np.sum(~np.isnan(col[stage == 0]))} CN "
            f"({int(np.nansum(col[stage == 0]))} converted)")

    if longitudinal:
        # later visits (m12, m24, ...) of the training patients as extra training rows; held-out and early-stopping
        # patients keep their baseline row only, so the evaluation is unchanged
        from ml.data.longitudinal import build_followup_cohort
        later = build_followup_cohort(adni_dir, baseline)
        later = later[later.diagnosis.isin(STAGES) & later.ptid.isin(set(cohort.ptid.iloc[tr]))].reset_index(drop=True)
        first = len(stage)
        X = np.vstack([X, pp.transform(later, "pooled")[0]])
        stage = np.concatenate([stage, later.diagnosis.map(STAGES.index).to_numpy()])
        risk = np.vstack([risk, later[["converted_12m", "converted_24m"]].to_numpy(float)])
        tr = np.concatenate([tr, np.arange(first, first + len(later))])
        log(f"- later visits: {len(later)} extra training rows from {later.ptid.nunique()} training patients; "
            f"24-month label known for {int(later['converted_24m'].notna().sum())} of them "
            f"({int(np.nansum(later['converted_24m']))} converted)")

    seeds = range(5)
    unified = [train(X, stage, risk, tr, va, s) for s in seeds]
    stage_only = [train(X, stage, risk, tr, va, s, w_risk=0.0) for s in seeds]
    risk_only = [train(X, stage, risk, tr, va, s, w_stage=0.0) for s in seeds]

    summary = {"version": VERSION, "trained": str(date.today()), "scenarios": {}}
    for scen, hidden in SCENARIOS.items():
        Xs = hide(X, hidden, n)
        log(f"\n## Held-out patients, {scen}\n")
        log("| model | stage accuracy | stage balanced acc | stage AUC | MCI 12-month risk AUC | MCI 24-month risk AUC "
            "| MCI 24-month balanced acc |\n|---|---|---|---|---|---|---|")
        rows = {}

        def row(name, ps, pr, pr_va, single=None):
            th = youden(risk[va][mci[va], 1], pr_va[mci[va], 1])
            st = stage_scores(stage[te], ps)
            r12 = risk_scores(risk[te][mci[te], 0], pr[mci[te], 0], 0.5)
            r24 = risk_scores(risk[te][mci[te], 1], pr[mci[te], 1], th)
            rows[name] = {"stage": st, "risk_12m_mci": r12, "risk_24m_mci": r24, "threshold_24m": th}
            if single:
                rows[name]["single_network_sd"] = single
            log(f"| {name} | {st['accuracy']:.3f} | {st['balanced_accuracy']:.3f} | {st['auc']:.3f} | {r12['auc']:.3f} "
                f"| {r24['auc']:.3f} | {r24['balanced_accuracy']:.3f} |")
            return st, r24

        ps, pr = predict(unified, Xs[te])
        _, pr_va = predict(unified, Xs[va])
        row("**single network, 5-seed ensemble**", ps, pr, pr_va)
        per = [(stage_scores(stage[te], predict([m], Xs[te])[0])["accuracy"],
                roc_auc_score(risk[te][mci[te] & ~np.isnan(risk[te][:, 1]), 1],
                              predict([m], Xs[te][mci[te] & ~np.isnan(risk[te][:, 1])])[1][:, 1])) for m in unified]
        a, u = np.array(per).T
        log(f"| single network, one seed (mean ± sd of 5) | {a.mean():.3f} ± {a.std():.3f} | | | "
            f"| {u.mean():.3f} ± {u.std():.3f} | |")
        ps2, _ = predict(stage_only, Xs[te])
        _, pr2 = predict(risk_only, Xs[te])
        _, pr2_va = predict(risk_only, Xs[va])
        row("two separate networks (today's platform design)", ps2, pr2, pr2_va)
        lr_s = LogisticRegression(C=0.1, max_iter=5000).fit(X[tr], stage[tr])
        lr_r = [LogisticRegression(C=0.1, max_iter=5000, class_weight="balanced").fit(
            X[tr][~np.isnan(risk[tr, k])], risk[tr, k][~np.isnan(risk[tr, k])]) for k in range(2)]
        pr3 = lambda x: np.column_stack([m.predict_proba(x)[:, 1] for m in lr_r])
        row("logistic regression (three separate models)", lr_s.predict_proba(Xs[te]), pr3(Xs[te]), pr3(Xs[va]))
        cm = confusion_matrix(stage[te], ps.argmax(1))
        log(f"\nSingle network, stage confusion (rows = true CN/MCI/AD, cols = predicted):\n```\n{cm}\n```")
        summary["scenarios"][scen] = rows

    out = OUT if not longitudinal else ROOT / "models" / "unified_longitudinal"
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"version": VERSION, "stages": STAGES, "horizons": HORIZONS, "hidden": [256, 128],
                "state_dicts": [m.state_dict() for m in unified]}, out / "unified_model.pt")
    (out / "preprocessor.json").write_text(json.dumps(pp.to_dict(), indent=1))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    tail = ["\n## Notes\n",
            "- One model file (models/unified/unified_model.pt: five copies of the same network averaged) answers "
            "both questions in one pass; weights load with torch.load(weights_only=True), no pickle.",
            "- The 24-month threshold is chosen on the early-stopping patients (Youden), never on the held-out ones.",
            "- ADNI's diagnosis is made with MMSE and CDR among other criteria, so stage accuracy with those tests "
            "is partly circular; the 'without MMSE and CDR-SB' and 'MRI + demographics only' tables are the honest "
            "measure of what the model adds.",
            "- Centralised prototype; the federated version trains the same network with FedAvg and DP-SGD.",
            "- ADNI participant data stays under the ADNI data use agreement; only aggregate results and weights "
            "are in this repository. Research prototype, not for diagnosis."]
    (ROOT / "docs" / "reports" / f"Unified_Model_Accuracy_Report{'_Longitudinal' if longitudinal else ''}.md").write_text("\n".join(lines + tail) + "\n",
                                                                               encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1], "--longitudinal" in sys.argv)
