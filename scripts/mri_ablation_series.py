"""Round-3 ablation (README section 7): series-level region-feature models on the dev folds - GBM vs logistic
regression, all vs key regions, z-scoring per sequence family. Run from the repo root after train_adni_mri.py register."""
import sys; sys.path.insert(0, "scripts")
import train_adni_mri as t, numpy as np
from collections import defaultdict
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score
x, meta, use = t.load()
y = np.array([int(m["label"]) for m in meta]); fam = np.array([t.FAMILIES.index(m["family"]) for m in meta])
test, fold = t.split(meta, use); subj = np.array([m["subject"] for m in meta])
dev = use & np.array([s in fold for s in subj]); fid = np.array([fold.get(s, -1) for s in subj])
F, names = t.region_features(x)
ses = np.array([m["subject"] + m["date"] for m in meta])
KEY = {17, 53, 18, 54, 4, 43, 5, 44, 14, 15, 1006, 2006, 1016, 2016, 1009, 2009, 1015, 2015, 1030, 2030}
key_cols = [i for i, n in enumerate(names) if n.startswith("brain") or int(n[1:].split("_")[0]) in KEY]
def famz(F):  # z-score each feature within sequence family (dev stats only)
    Z = F.copy()
    for f in np.unique(fam):
        m = fam == f; d = m & dev
        Z[m] = (F[m] - F[d].mean(0)) / (F[d].std(0) + 1e-6)
    return Z
Fz = famz(F)
def run(name, X, mk, fams=None):
    sel = dev if fams is None else dev & np.isin(fam, [t.FAMILIES.index(f) for f in fams])
    P = np.zeros((len(X), 3)); 
    for k in range(t.FOLDS):
        tr, te = np.where(sel & (fid != k))[0], np.where(sel & (fid == k))[0]
        c = mk().fit(X[tr], y[tr]); P[te] = c.predict_proba(X[te])
    idx = np.where(sel)[0]
    sb = balanced_accuracy_score(y[idx], P[idx].argmax(1))
    g = defaultdict(list)
    for i in idx: g[ses[i]].append(i)
    ys = [y[v[0]] for v in g.values()]; ps = [P[v].mean(0).argmax() for v in g.values()]
    print(f"{name:<44} series bacc {sb:.3f}  session bacc {balanced_accuracy_score(ys, ps):.3f}  acc {np.mean(np.array(ys)==np.array(ps)):.3f}  ({len(g)} sessions)", flush=True)
oh = np.eye(len(t.FAMILIES))[fam]
LR = lambda C: (lambda: LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))
GB = lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.03, max_depth=3, min_samples_leaf=60, l2_regularization=5, class_weight="balanced", random_state=0)
run("v3 baseline: GBM all feats raw", np.column_stack([F, fam]), GB)
run("GBM all feats famz", np.column_stack([Fz, oh]), GB)
run("GBM key regions famz", np.column_stack([Fz[:, key_cols], oh]), GB)
for C in [0.001, 0.01, 0.1]:
    run(f"LogReg C={C} all famz", np.column_stack([Fz, oh]), LR(C))
    run(f"LogReg C={C} key famz", np.column_stack([Fz[:, key_cols], oh]), LR(C))
run("LogReg C=0.01 key famz, T1 only", Fz[:, key_cols], LR(0.01), ["T1"])
run("LogReg C=0.01 key famz, T1+FLAIR+T2", np.column_stack([Fz[:, key_cols], oh]), LR(0.01), ["T1", "FLAIR", "T2PD", "T2STAR"])
