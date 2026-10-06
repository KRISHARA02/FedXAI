"""Final CN / MCI / AD model on ADNI + OASIS-2 MRI.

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
    out = ["# CN / MCI / AD model (ADNI + OASIS-2): results\n"]
    for src, d in [("ADNI", dev[dev.source == "ADNI"]), ("OASIS", dev[dev.source == "OASIS"])]:
        out.append(f"- development: {src} {d.subject.nunique()} patients, {len(d)} sessions, {int(d.n_series.sum())} series")

    # 1. cross-validation: does adding OASIS help?
    out.append("\n## Cross-validation on development patients (session level, image model)\n")
    out.append("| trained on | scored on | result |\n|---|---|---|")
    P_comb = np.zeros((len(dev), 3))
    for train_src in (["ADNI"], ["ADNI", "OASIS"]):
        P = np.zeros((len(dev), 3))
        for k in range(t.FOLDS):
            tr = ((dev.fold != k) & dev.source.isin(train_src)).values; va = (dev.fold == k).values
            P[va] = image_lr().fit(dev.loc[tr, img_cols].values, dev.y.values[tr]).predict_proba(dev.loc[va, img_cols].values)
        if len(train_src) == 2:
            P_comb = P
        for src in ("ADNI", "OASIS"):
            m = (dev.source == src).values
            out.append(f"| {' + '.join(train_src)} | {src} | {scores(dev.y.values[m], P[m].argmax(1), P[m])} |")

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
    for src, m in [("ALL", np.ones(len(te), bool)), ("ADNI", (te.source == "ADNI").values),
                   ("OASIS", (te.source == "OASIS").values)]:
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
        out.append(f"| {s} | {g.source.iloc[0]} | {len(g)} | {f('y')} | {f('pred')} | {r}/{len(g)} |")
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
    te.drop(columns=img_cols + fs_cols).to_csv(t.EXP / "final_test_sessions.csv", index=False)
    with open(t.EXP / "final_model.pkl", "wb") as f:
        pickle.dump({"image_model": img, "model": clf, "kind": kind, "image_cols": img_cols, "fs_cols": fs_cols,
                     "family_stats": stats, "region_feature_names": [names[c] for c in kc],
                     "classes": C, "families": t.FAMILIES}, f)
    print(text)


if __name__ == "__main__":
    main()
