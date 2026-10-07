"""Round-4 ablation (README section 7): per-visit models - image features vs ADNI FreeSurfer volumes vs both,
and stacking. Needs the ADNI tables zip. Run from the repo root."""
import sys, zipfile; sys.path.insert(0, "scripts")
import train_adni_mri as t, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
x, meta, use = t.load()
y = np.array([int(m["label"]) for m in meta]); fam = np.array([t.FAMILIES.index(m["family"]) for m in meta])
test, fold = t.split(meta, use)
F, names = t.region_features(x)
KEY = {17, 53, 18, 54, 4, 43, 5, 44, 14, 15, 1006, 2006, 1016, 2016, 1009, 2009, 1015, 2015, 1030, 2030}
kc = [i for i, n in enumerate(names) if n.startswith("brain") or int(n[1:].split("_")[0]) in KEY]
dev_s = np.array([m["subject"] in fold for m in meta]) & use
Fz = F[:, kc].copy()
for f in np.unique(fam):
    mm = fam == f; d = mm & dev_s
    Fz[mm] = (F[mm][:, kc] - F[d][:, kc].mean(0)) / (F[d][:, kc].std(0) + 1e-6)
# session table: image features = mean per family (NaN if family absent)
df = pd.DataFrame({"subject": [m["subject"] for m in meta], "date": [m["date"] for m in meta], "y": y, "fam": fam, "use": use})
img_cols = []
for f in range(len(t.FAMILIES)):
    cols = [f"{t.FAMILIES[f]}_{names[c]}" for c in kc]; img_cols += cols
    df[cols] = np.where((fam == f)[:, None], Fz, np.nan)
ses = df[df.use].groupby(["subject", "date"]).agg({**{c: "mean" for c in img_cols}, "y": "first"}).reset_index()
# UCSF FreeSurfer volumetrics, nearest row of same subject within 30 days
z = zipfile.ZipFile("../Dataset/ADNI/Tables_05Oct2026.zip")
u = pd.read_csv(z.open("All_Subjects_UCSFFSX7_05Oct2026.csv"), low_memory=False)
u["EXAMDATE"] = pd.to_datetime(u.EXAMDATE, errors="coerce")
st = [c for c in u.columns if c.startswith("ST") and pd.api.types.is_numeric_dtype(u[c])]
icv = u["ST10CV"] if "ST10CV" in u else 1
vol = [c for c in st if c.endswith(("SV", "CV")) and c != "ST10CV"]
u[vol] = u[vol].div(icv, axis=0) * 1e3
rows = []
for s, d in zip(ses.subject, ses.date):
    uu = u[u.PTID == s]
    g = (uu.EXAMDATE - pd.Timestamp(d)).abs().dt.days
    rows.append(uu.loc[g.idxmin(), st].values if len(uu) and g.min() <= 30 else np.full(len(st), np.nan))
fs_cols = [f"FS_{c}" for c in st]
ses[fs_cols] = np.array(rows, dtype=float)
has_fs = ses[fs_cols].notna().any(axis=1)
print(f"sessions {len(ses)}, with FreeSurfer row {has_fs.sum()}; ICV col present: {'ST10CV' in u}")
ses["fold"] = ses.subject.map(lambda s: fold.get(s, -1)); devs = ses[ses.fold >= 0]
LR = lambda C: lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=C, max_iter=5000, class_weight="balanced"))
GB = lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.03, max_depth=3, min_samples_leaf=15, l2_regularization=3, class_weight="balanced", random_state=0)
def run(name, cols, mk):
    P = np.zeros((len(devs), 3))
    for k in range(t.FOLDS):
        tr, te = (devs.fold != k).values, (devs.fold == k).values
        P[te] = mk().fit(devs.loc[tr, cols].values, devs.y.values[tr]).predict_proba(devs.loc[te, cols].values)
    p = P.argmax(1); yy = devs.y.values
    print(f"{name:<40} session bacc {balanced_accuracy_score(yy, p):.3f} acc {np.mean(p == yy):.3f}  CN-vs-AD acc {np.mean(p[yy != 1] == yy[yy != 1]):.3f}", flush=True)
    return P
for C in [0.01, 0.1]:
    run(f"image only LR C={C}", img_cols, LR(C))
    run(f"FreeSurfer only LR C={C}", fs_cols, LR(C))
    run(f"image + FreeSurfer LR C={C}", img_cols + fs_cols, LR(C))
run("image only GBM", img_cols, GB)
run("FreeSurfer only GBM", fs_cols, GB)
run("image + FreeSurfer GBM", img_cols + fs_cols, GB)
# stacking: image model -> 3 OOF probs per session, appended to FreeSurfer features
Pimg = run("image only LR C=0.01 (for stack)", img_cols, LR(0.01))
devs = devs.copy(); devs[["img_CN", "img_MCI", "img_AD"]] = Pimg
t1c = [c for c in img_cols if c.startswith("T1_")]
for C in [0.003, 0.01, 0.03]:
    run(f"FreeSurfer + image-probs LR C={C}", fs_cols + ["img_CN", "img_MCI", "img_AD"], LR(C))
run("FreeSurfer + T1 image feats LR C=0.01", fs_cols + t1c, LR(0.01))
run("FreeSurfer + image-probs GBM", fs_cols + ["img_CN", "img_MCI", "img_AD"], GB)
