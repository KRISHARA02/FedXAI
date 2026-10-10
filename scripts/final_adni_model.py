"""Final CN / MCI / AD model on ADNI + OASIS-2 + OASIS-1 MRI.

Every series -> registered to the study template -> atlas-region features (key Alzheimer regions), z-scored within
sequence family -> mean per scan session -> logistic regression. If the ADNI Tables zip is present, its FreeSurfer
volumetrics (UCSFFSX7) are stacked on top with gradient boosting, as in the ADNI-only run.

1. Cross-validation on development patients: ADNI-only training vs ADNI+OASIS training, scored per source,
   so we see whether the extra patients help.
2. Train on all development patients, score held-out patients once (ADNI test set unchanged from the ADNI-only run).

  python scripts/final_adni_model.py      (WSL; needs train_adni_mri.py prep / register / prep_oasis outputs)
"""

import pickle
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
import train_adni_mri as t  # noqa: E402

KEY = {17, 53, 18, 54, 4, 43, 5, 44, 14, 15, 1006, 2006, 1016, 2016, 1009, 2009, 1015, 2015, 1030, 2030}
# hippocampus, amygdala, lateral + inferior-lateral ventricles, 3rd/4th ventricle, entorhinal, parahippocampal,
# inferior temporal, middle temporal, superior temporal (FreeSurfer label ids)
IMG_P = ["img_CN", "img_MCI", "img_AD"]
TABLES = t.DATA / "Tables_05Oct2026.zip"
C = t.CLASSES
SOURCES = ["ADNI", "OASIS", "OASIS1"]
NAME = {"ADNI": "ADNI", "OASIS": "OASIS-2", "OASIS1": "OASIS-1"}


def image_lr():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=0.01, max_iter=5000, class_weight="balanced"))


def final_gbm():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.03, max_depth=3, min_samples_leaf=15,
                                          l2_regularization=3, class_weight="balanced", random_state=0)


def sessions_table():
    x, meta, use = t.load()
    y = np.array([int(m["label"]) for m in meta]); fam = np.array([t.FAMILIES.index(m["family"]) for m in meta])
    test, fold = t.split(meta, use)
    F, names = t.region_features(x)
    kc = [i for i, n in enumerate(names) if n.startswith("brain") or int(n[1:].split("_")[0]) in KEY]
    devmask = use & np.array([m["subject"] in fold for m in meta])
    Fz, stats = np.empty((len(F), len(kc))), {}
    for f in np.unique(fam):  # z-score within sequence family, development statistics only
        mm, d = fam == f, (fam == f) & devmask
        mu, sd = F[d][:, kc].mean(0), F[d][:, kc].std(0) + 1e-6
        Fz[mm] = (F[mm][:, kc] - mu) / sd; stats[int(f)] = (mu, sd)
    cols = {f"{t.FAMILIES[f]}_{names[c]}": np.where(fam == f, Fz[:, j], np.nan)
            for f in range(len(t.FAMILIES)) for j, c in enumerate(kc)}
    df = pd.DataFrame({"subject": [m["subject"] for m in meta], "date": [m["date"] for m in meta], "y": y,
                       "source": [m["source"] for m in meta], "n_series": 1,
                       "ok": [m["ok"] == "True" for m in meta], **cols})
    img_cols = list(cols)
    ses = df[df.ok].groupby(["subject", "date"]).agg({**{c: "mean" for c in img_cols}, "y": "first",
                                                     "source": "first", "n_series": "sum"}).reset_index()
    fs_cols = []
    if TABLES.exists():  # ADNI FreeSurfer volumetrics of the same visit (OASIS rows stay NaN)
        u = pd.read_csv(zipfile.ZipFile(TABLES).open("All_Subjects_UCSFFSX7_05Oct2026.csv"), low_memory=False)
        u["EXAMDATE"] = pd.to_datetime(u.EXAMDATE, errors="coerce")
        st = [c for c in u.columns if c.startswith("ST") and pd.api.types.is_numeric_dtype(u[c])]
        vol = [c for c in st if c.endswith(("SV", "CV")) and c != "ST10CV"]
        u[vol] = u[vol].div(u["ST10CV"], axis=0) * 1e3
        rows = []
        for s, d, src in zip(ses.subject, ses.date, ses.source):
            uu = u[u.PTID == s] if src == "ADNI" else u.iloc[:0]
            g = (uu.EXAMDATE - pd.Timestamp(d)).abs().dt.days if len(uu) else pd.Series(dtype=float)
            rows.append(uu.loc[g.idxmin(), st].values if len(uu) and g.min() <= 30 else np.full(len(st), np.nan))
        fs_cols = [f"FS_{c}" for c in st]
        ses = pd.concat([ses, pd.DataFrame(np.array(rows, float), columns=fs_cols)], axis=1)
    ses["fold"] = ses.subject.map(lambda s: fold.get(s, -1))
    ses["split"] = np.where(ses.subject.isin(test), "test", np.where(ses.fold >= 0, "dev", "none"))
    ses.loc[ses.y < 0, "split"] = "unlabelled"
    return ses, img_cols, fs_cols, stats, names, kc


def export_image_model(img, img_cols, stats, region_names, kc):
    """Plain arrays (no pickle: safe to load from a repo, no scikit-learn version lock) -> models/mri/."""
    imp, sc, lr = img.named_steps["simpleimputer"], img.named_steps["standardscaler"], img.named_steps["logisticregression"]
    nf = len(t.FAMILIES)
    mu = np.full((nf, len(kc)), np.nan); sd = np.full((nf, len(kc)), np.nan)
    for f, (m, s) in stats.items():
        mu[f], sd[f] = m, s
    np.savez(t.MODEL_DIR / "image_model.npz", columns=np.array(img_cols), impute=imp.statistics_, mean=sc.mean_,
             scale=sc.scale_, coef=lr.coef_, intercept=lr.intercept_, classes=np.array(C),
             families=np.array(t.FAMILIES), region_names=np.array(region_names), region_cols=np.array(kc),
             family_mean=mu, family_sd=sd)


def write_summary_report(results, sources, dev, te, kind):
    """docs/reports/MRI_Model_Accuracy_Report.md: method + aggregate results only (no patient rows, IDs or dates:
    those stay in the git-ignored experiments/ report). PDF: python scripts/generate_pdf.py <md> <pdf>."""
    from datetime import date
    n = lambda d, s: f"{d[d.source == s].subject.nunique()} patients / {len(d[d.source == s])} visits"
    lines = [
        "# FedXAI MRI image model: accuracy report", "",
        f"Generated {date.today().isoformat()} by `scripts/final_adni_model.py`. Research prototype, not for diagnosis.", "",
        "## What the model does", "",
        "Predicts CN (cognitively normal), MCI (mild cognitive impairment) or AD (Alzheimer's dementia) for one "
        "patient visit from its MRI scans alone. Every scan of the visit is rebuilt as a 3D volume, affinely "
        "registered to a study template, skull-stripped with a FastSurfer brain mask, and measured in the brain "
        "regions Alzheimer's disease affects first (hippocampus, amygdala, ventricles, entorhinal, parahippocampal "
        "and temporal cortex): mean intensity, dark (CSF) fraction, bright fraction and spread. A logistic "
        f"regression on the visit's averaged measurements gives the class probabilities. Final model: {kind}.", "",
        "## Data", "",
        "| Dataset | Scans | Labels | Development | Held out (test) |", "|---|---|---|---|---|",
    ]
    desc = {"ADNI": ("raw DICOM, every sequence type", "ADNI diagnosis nearest the scan date"),
            "OASIS": ("T1 MPRAGE, longitudinal", "CDR 0 = CN, 0.5 = MCI, >= 1 = AD"),
            "OASIS1": ("T1 MPRAGE, cross-sectional (+ rescans)", "CDR 0 = CN, 0.5 = MCI, >= 1 = AD; no-CDR young controls excluded")}
    for s in sources:
        lines.append(f"| {NAME[s]} | {desc[s][0]} | {desc[s][1]} | {n(dev, s)} | {n(te, s)} |")
    lines += ["", "Patients are split once per dataset: 20 % held out and used only for the final scores below; "
              "the rest are used with 4-fold patient-level cross-validation. A patient's visits are never split "
              "between training and test.", "",
              "Metrics: accuracy over visits; balanced accuracy = mean recall of the three classes (chance = 0.33); "
              "AUC = macro one-vs-rest; \"CN vs AD\" leaves MCI visits out.", "", results.split("\n", 1)[1].strip(), "",
              "## Limitations", "",
              "- MCI is the weak class: its structural changes are small, and OASIS CDR 0.5 mixes MCI with very mild "
              "Alzheimer's dementia.",
              "- Registration is affine at about 3 mm per voxel; full-resolution segmentation per scan would measure "
              "the hippocampus better.",
              "- Each dataset comes from its own scanners; a model transfers poorly to a site it has not seen "
              "(see the cross-validation table), which is the case for federated training at each hospital.",
              "- OASIS left-right orientation is ambiguous (its headers carry none).", ""]
    out_dir = t.ROOT / "docs" / "reports"; out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "MRI_Model_Accuracy_Report.md").write_text("\n".join(lines), encoding="utf-8")


def scores(yy, pp, prob=None):
    s = f"accuracy {np.mean(pp == yy):.3f}, balanced accuracy {balanced_accuracy_score(yy, pp):.3f}"
    if prob is not None and len(np.unique(yy)) == 3:
        s += f", AUC {roc_auc_score(yy, prob, multi_class='ovr', average='macro'):.3f}"
    cnad = yy != 1
    if prob is not None and len(np.unique(yy[cnad])) == 2:
        p2 = prob[cnad, 2] / (prob[cnad, 0] + prob[cnad, 2] + 1e-9)
        s += (f" | CN vs AD: accuracy {np.mean(np.where(p2 > 0.5, 2, 0) == yy[cnad]):.3f}, "
              f"AUC {roc_auc_score((yy[cnad] == 2).astype(int), p2):.3f}")
    return s


def main():
    ses, img_cols, fs_cols, stats, names, kc = sessions_table()
    dev, te, unl = (ses[ses.split == s].copy() for s in ("dev", "test", "unlabelled"))
    sources = [s for s in SOURCES if (ses.source == s).any()]
    out = [f"# CN / MCI / AD model ({' + '.join(NAME[s] for s in sources)}): results\n"]
    for src in sources:
        d = dev[dev.source == src]
        out.append(f"- development: {NAME[src]} {d.subject.nunique()} patients, {len(d)} visits, {int(d.n_series.sum())} scans")

    # 1. cross-validation: each dataset alone vs all together, scored per dataset
    out.append("\n## Cross-validation on development patients (per visit, image model)\n")
    out.append("| trained on | scored on | result |\n|---|---|---|")
    P_comb = np.zeros((len(dev), 3))
    for train_src in [[s] for s in sources] + ([sources] if len(sources) > 1 else []):
        P = np.full((len(dev), 3), np.nan)
        for k in range(t.FOLDS):
            tr = ((dev.fold != k) & dev.source.isin(train_src)).values; va = (dev.fold == k).values
            P[va] = image_lr().fit(dev.loc[tr, img_cols].values, dev.y.values[tr]).predict_proba(dev.loc[va, img_cols].values)
        if train_src == sources:
            P_comb = P
        for src in sources:
            m = (dev.source == src).values
            out.append(f"| {' + '.join(NAME[s] for s in train_src)} | {NAME[src]} | "
                       f"{scores(dev.y.values[m], P[m].argmax(1), P[m])} |")

    # 2. final model on all development patients
    img = image_lr().fit(dev[img_cols].values, dev.y.values)
    for d in (te, unl):
        if len(d):
            d[IMG_P] = img.predict_proba(d[img_cols].values)
    if fs_cols:
        dev[IMG_P] = P_comb  # out-of-fold, so the stacker never sees leaked image predictions
        feats = fs_cols + IMG_P
        clf = final_gbm().fit(dev[feats].values, dev.y.values)
        predict = lambda d: clf.predict_proba(d[feats].values)
        kind = "image model + ADNI FreeSurfer volumetrics (stacked)"
    else:
        clf, predict, kind = img, (lambda d: d[IMG_P].values), "image model only (ADNI Tables zip not present)"
    pt = predict(te); te["pred"] = pt.argmax(1); te[["p_CN", "p_MCI", "p_AD"]] = pt.round(3)

    out.append(f"\n## Held-out patients (never used for training or choices): {kind}\n")
    for src, m in [("All datasets", np.ones(len(te), bool))] + [(NAME[s], (te.source == s).values) for s in sources]:
        if m.any():
            yy, pp = te.y.values[m], te.pred.values[m]
            out += [f"### {src}: {te.subject[m].nunique()} patients, {m.sum()} sessions\n",
                    f"- {scores(yy, pp, pt[m])}", "```",
                    classification_report(yy, pp, labels=[0, 1, 2], target_names=C, digits=3, zero_division=0),
                    "confusion (rows = true CN/MCI/AD, cols = predicted)",
                    str(confusion_matrix(yy, pp, labels=[0, 1, 2])), "```"]
    out += ["\n## Per held-out patient\n", "| patient | source | visits | true (visits) | predicted (visits) | right |",
            "|---|---|---|---|---|---|"]
    allright = 0
    for s, g in te.groupby("subject"):
        r = int((g.y == g.pred).sum()); allright += r == len(g)
        f = lambda col: ", ".join(f"{C[k]}x{v}" for k, v in g[col].value_counts().sort_index().items())
        out.append(f"| {s} | {NAME[g.source.iloc[0]]} | {len(g)} | {f('y')} | {f('pred')} | {r}/{len(g)} |")
    out.append(f"\nPatients with every visit right: {allright}/{te.subject.nunique()}")
    out += ["\n## Every held-out session\n", "| patient | visit | series | true | predicted | p(CN, MCI, AD) |",
            "|---|---|---|---|---|---|"]
    for _, r in te.sort_values(["source", "subject", "date"]).iterrows():
        out.append(f"| {r.subject} | {r.date} | {int(r.n_series)} | {C[int(r.y)]} | {C[int(r.pred)]}"
                   f"{'' if r.y == r.pred else ' ✗'} | {r.p_CN:.2f}, {r.p_MCI:.2f}, {r.p_AD:.2f} |")
    if len(unl):
        out += ["\n## Sessions with no diagnosis on file (prediction only)\n"] + [
            f"- {r.subject} {r.date}: **{C[int(p.argmax())]}** (p = {', '.join(f'{q:.2f}' for q in p)})"
            for (_, r), p in zip(unl.iterrows(), predict(unl))]
    text = "\n".join(out)
    (t.EXP / "FINAL_TEST_REPORT.md").write_text(text, encoding="utf-8")
    write_summary_report(text.split("\n## Per held-out patient")[0], sources, dev, te, kind)
    te.drop(columns=img_cols + fs_cols).to_csv(t.EXP / "final_test_sessions.csv", index=False)
    export_image_model(img, img_cols, stats, [names[c] for c in kc], kc)
    with open(t.EXP / "final_model.pkl", "wb") as f:
        pickle.dump({"image_model": img, "model": clf, "kind": kind, "image_cols": img_cols, "fs_cols": fs_cols,
                     "family_stats": stats, "region_feature_names": [names[c] for c in kc],
                     "classes": C, "families": t.FAMILIES}, f)
    print(text)


if __name__ == "__main__":
    main()
