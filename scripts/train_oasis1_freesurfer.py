"""OASIS-1 dementia model on FreeSurfer measurements (aseg volumes + aparc cortical thickness/volume/area).

Labels: CDR 0 = CN, CDR 0.5 = very mild dementia / MCI, CDR >= 1 = AD. Subjects without CDR (mostly young
controls) and the MR2 reliability rescans are left out. Inputs are the MRI measurements plus age and sex; MMSE
is only used in a separately labelled variant because it is a cognitive test, not imaging.

Held-out test = the same 47 OASIS-1 patients held out by scripts/train_adni_mri.py, so scores are comparable
with docs/reports/MRI_Model_Accuracy_Report.md. Model choice uses repeated 5-fold CV on the other patients only.

usage: python scripts/train_oasis1_freesurfer.py STATS_DIR OASIS1_CSV
  STATS_DIR   folder holding disc*/OAS1_xxxx_MR1/stats/*.stats (extracted from oasis_cs_freesurfer_disc*.tar.gz)
"""
import csv
import json
import sys
import warnings
from datetime import date
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")  # sklearn FutureWarnings flood the log
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "models" / "oasis1_freesurfer"
FIRST_YEAR = 2026  # model versions are <year since FIRST_YEAR + 1>.<month trained>: September 2026 = 1.9


def model_version(d):
    return f"{d.year - FIRST_YEAR + 1}.{d.month}"


VERSION = model_version(date.today())


def read_stats(d):
    """One flat dict of FreeSurfer measurements for a session's stats/ folder, volumes divided by ICV."""
    f = {}
    for line in open(d / "aseg.stats"):
        if line.startswith("# Measure"):
            p = [s.strip() for s in line[10:].split(",")]
            f["aseg_" + p[1]] = float(p[3])
        elif not line.startswith("#"):
            p = line.split()
            f[f"vol_{p[4]}"] = float(p[3])
    icv = f["aseg_ICV"]
    f = {k: (v / icv if k != "aseg_ICV" else v) for k, v in f.items()}
    for h in ("lh", "rh"):
        for line in open(d / f"{h}.aparc.stats"):
            if not line.startswith("#"):
                p = line.split()
                if p[0] != "unknown":
                    f[f"{h}_{p[0]}_thick"] = float(p[4])
                    f[f"{h}_{p[0]}_gray"] = float(p[3]) / icv
                    f[f"{h}_{p[0]}_area"] = float(p[2]) / icv ** (2 / 3)
    return f


def load(stats_dir, csv_path):
    demo = {r["ID"]: r for r in csv.DictReader(open(csv_path))}
    rows = []
    for d in sorted(Path(stats_dir).glob("disc*/OAS1_*_MR1/stats")):
        sid = d.parent.name
        r = demo.get(sid)
        if not r or r["CDR"] in ("", "N/A"):
            continue
        f = read_stats(d)
        f["age"], f["female"] = float(r["Age"]), float(r["M/F"] == "F")
        rows.append((sid, f, float(r["CDR"]), float(r["MMSE"]) if r["MMSE"] not in ("", "N/A") else np.nan))
    names = sorted(set.intersection(*(set(f) for _, f, _, _ in rows)))
    X = np.array([[f[n] for n in names] for _, f, _, _ in rows])
    cdr = np.array([c for *_, c, _ in rows])
    mmse = np.array([m for *_, m in rows])
    return [s for s, *_ in rows], names, X, cdr, mmse


# Regions Alzheimer's atrophy hits first (medial temporal lobe, ventricles, posterior cortex) + global measures.
ROI = ["Hippocampus", "Amygdala", "Inf-Lat-Vent", "Lateral-Ventricle", "3rd-Ventricle", "entorhinal", "parahippocampal",
       "inferiortemporal", "middletemporal", "superiortemporal", "bankssts", "fusiform", "temporalpole", "precuneus",
       "isthmuscingulate", "posteriorcingulate", "inferiorparietal", "supramarginal", "BrainSeg", "Cortex"]


def roi_columns(names):
    return [i for i, n in enumerate(names) if n in ("age", "female", "mmse")
            or (any(k in n for k in ROI) and not n.endswith("_area"))]


def heldout_subjects():
    """The OASIS-1 test patients of the earlier image model (experiments/adni_mri/final_test_sessions.csv)."""
    p = ROOT / "experiments" / "adni_mri" / "final_test_sessions.csv"
    return {r["subject"] for r in csv.DictReader(open(p)) if r["source"] == "OASIS1"}


def candidates():
    lin = lambda C: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))
    return {
        "logreg_C0.01": lin(0.01), "logreg_C0.05": lin(0.05), "logreg_C0.2": lin(0.2),
        "svm_rbf": make_pipeline(StandardScaler(), SVC(C=1, probability=True, random_state=0)),
        "random_forest": RandomForestClassifier(500, min_samples_leaf=2, random_state=0, n_jobs=-1),
        "grad_boost": HistGradientBoostingClassifier(learning_rate=0.05, max_depth=3, max_iter=200, random_state=0),
        "ensemble": VotingClassifier([
            ("lr", lin(0.05)),
            ("svm", make_pipeline(StandardScaler(), SVC(C=1, probability=True, random_state=0))),
            ("rf", RandomForestClassifier(500, min_samples_leaf=2, random_state=0, n_jobs=-1))], voting="soft"),
    }


def scores(y, p):
    pred = p.argmax(1)
    auc = roc_auc_score(y, p[:, 1]) if p.shape[1] == 2 else roc_auc_score(y, p, multi_class="ovr")
    return {"accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred), "auc": auc}


def cv_scores(model, X, y, reps=5):
    """Repeated stratified 5-fold CV; mean of per-repeat scores."""
    res = []
    for r in range(reps):
        p = np.zeros((len(y), len(set(y))))
        for tr, te in RepeatedStratifiedKFold(n_splits=5, n_repeats=1, random_state=r).split(X, y):
            p[te] = clone(model).fit(X[tr], y[tr]).predict_proba(X[te])
        res.append(scores(y, p))
    return {k: float(np.mean([s[k] for s in res])) for k in res[0]} | {"acc_sd": float(np.std([s["accuracy"] for s in res]))}


def run(task, X, y, test, classes, log, names):
    dev = ~test
    sets = {"all": list(range(X.shape[1])), "roi": roi_columns(names)}
    log(f"\n## {task}: dev {dev.sum()} patients {np.bincount(y[dev]).tolist()}, "
        f"held-out {test.sum()} patients {np.bincount(y[test]).tolist()} ({'/'.join(classes)})")
    cvres = {(f, n): cv_scores(m, X[dev][:, c], y[dev]) for f, c in sets.items() for n, m in candidates().items()}
    log("\n| features | model (5x repeated 5-fold CV on dev) | accuracy | balanced acc | AUC |\n|---|---|---|---|---|")
    for (f, n), s in cvres.items():
        log(f"| {f} ({len(sets[f])}) | {n} | {s['accuracy']:.3f} ± {s['acc_sd']:.3f} | {s['balanced_accuracy']:.3f} | {s['auc']:.3f} |")
    key = max(cvres, key=lambda k: (cvres[k]["balanced_accuracy"] + cvres[k]["accuracy"], cvres[k]["auc"]))
    cols, best = sets[key[0]], f"{key[1]} on {key[0]} features"
    model = clone(candidates()[key[1]]).fit(X[dev][:, cols], y[dev])
    p = model.predict_proba(X[test][:, cols])
    s = scores(y[test], p)
    log(f"\nchosen by dev CV: **{best}**. Held-out test: accuracy **{s['accuracy']:.3f}**, "
        f"balanced accuracy {s['balanced_accuracy']:.3f}, AUC {s['auc']:.3f}")
    log("```\n" + classification_report(y[test], p.argmax(1), target_names=classes, digits=3, zero_division=0)
        + f"\nconfusion (rows = true, cols = predicted)\n{confusion_matrix(y[test], p.argmax(1))}\n```")
    allcv = cv_scores(candidates()[key[1]], X[:, cols], y, reps=10)
    log(f"All {len(y)} patients, 10x repeated 5-fold CV with {best}: accuracy {allcv['accuracy']:.3f} "
        f"± {allcv['acc_sd']:.3f}, balanced accuracy {allcv['balanced_accuracy']:.3f}, AUC {allcv['auc']:.3f}")
    # For comparison: the best logistic regression (simplest, explainable per feature).
    lkey = max((k for k in cvres if k[1].startswith("logreg")),
               key=lambda k: cvres[k]["balanced_accuracy"] + cvres[k]["accuracy"])
    lcols = sets[lkey[0]]
    lmodel = model if lkey == key else clone(candidates()[lkey[1]]).fit(X[dev][:, lcols], y[dev])
    ls = scores(y[test], lmodel.predict_proba(X[test][:, lcols]))
    baseline = {"model": f"{lkey[1]} on {lkey[0]} features", "heldout": ls}
    if lkey != key:
        log(f"Best logistic regression for comparison ({baseline['model']}): held-out accuracy {ls['accuracy']:.3f}, "
            f"balanced accuracy {ls['balanced_accuracy']:.3f}, AUC {ls['auc']:.3f}")
    return best, model, s, cvres[key], allcv, [names[i] for i in cols], baseline


def save(model, feats, classes, path):
    """No pickle. Logistic regression -> <path>.npz as plain arrays
    (p(class 1) = sigmoid(((x - mean) / scale) @ coef + intercept)); any other model -> <path>.skops. Returns the file."""
    meta = {"version": VERSION, "features": list(feats), "classes": list(classes)}
    if hasattr(model, "steps") and isinstance(model[-1], LogisticRegression) and len(model.steps) == 2:
        sc, lr = model[0], model[-1]
        np.savez(path.with_suffix(".npz"), mean=sc.mean_, scale=sc.scale_, coef=lr.coef_, intercept=lr.intercept_,
                 **{k: np.array(v) for k, v in meta.items()})
        return path.with_suffix(".npz")
    import skops.io as sio
    sio.dump({"model": model} | meta, path.with_suffix(".skops"))
    p = path.with_suffix(".skops")
    assert np.allclose(load_model(p)["model"].predict_proba(np.zeros((1, len(feats)))),
                       model.predict_proba(np.zeros((1, len(feats)))))  # round trip
    return p


def load_model(path):
    """Load a .skops model, trusting only scikit-learn and NumPy types (refuses anything else in the file)."""
    import skops.io as sio
    types = sio.get_untrusted_types(file=path)
    bad = [t for t in types if not t.startswith(("sklearn.", "numpy."))]
    if bad:
        raise ValueError(f"{path}: refusing to load untrusted types {bad}")
    return sio.load(path, trusted=types)


def main(stats_dir, csv_path):
    subj, names, X, cdr, mmse = load(stats_dir, csv_path)
    test = np.array([s.rsplit("_", 1)[0] in heldout_subjects() for s in subj])  # OAS1_0001_MR1 -> OAS1_0001
    lines = []
    log = lambda s: (print(s, flush=True), lines.append(s))
    log(f"# OASIS-1 FreeSurfer model v{VERSION}: accuracy report\n\nTrained {date.today()}. {len(subj)} patients with CDR, {X.shape[1]} features "
        f"(aseg volumes / ICV, aparc thickness, grey volume and area per region, age, sex). Held-out: "
        f"{test.sum()} of the {len(heldout_subjects())} earlier OASIS-1 test patients (the rest have no FreeSurfer "
        f"output in the release).")
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    ad = (cdr > 0).astype(int)
    three = np.digitize(cdr, [0.25, 0.75])
    Xm = np.column_stack([X, np.nan_to_num(mmse, nan=np.nanmedian(mmse))])
    keep = cdr != 0.5
    for task, XX, y, cls, key, rows in [
        ("CN vs dementia (CDR 0 vs CDR >= 0.5), MRI + age/sex", X, ad, ["CN", "Dementia"], "binary_mri", None),
        ("CN vs AD (CDR 0 vs CDR >= 1, CDR 0.5 left out), MRI + age/sex", X, ad, ["CN", "AD"], "cn_vs_ad_mri", keep),
        ("CN / very mild (CDR 0.5) / AD (CDR >= 1), MRI + age/sex", X, three, ["CN", "MCI", "AD"], "3class_mri", None),
        ("CN vs dementia, MRI + age/sex + MMSE (not imaging-only)", Xm, ad, ["CN", "Dementia"], "binary_mri_mmse", None),
        ("CN / MCI / AD, MRI + age/sex + MMSE (not imaging-only)", Xm, three, ["CN", "MCI", "AD"], "3class_mri_mmse", None),
    ]:
        r = np.ones(len(y), bool) if rows is None else rows
        nm = names + (["mmse"] if XX.shape[1] > len(names) else [])
        best, model, s, cvs, allcv, feats, baseline = run(task, XX[r], y[r], test[r], cls, log, nm)
        summary[key] = {"model": best, "heldout": s, "dev_cv": cvs, "all_cv": allcv, "logreg_baseline": baseline}
        if key in ("binary_mri", "cn_vs_ad_mri"):
            summary[key]["file"] = save(model, feats, cls, OUT / f"model_{key}").name
    (OUT / "summary.json").write_text(json.dumps({"version": VERSION, "trained": str(date.today())} | summary, indent=2))
    head = ["## Summary\n", "| task | model | held-out accuracy | held-out balanced acc | held-out AUC "
            "| all-patient CV accuracy |", "|---|---|---|---|---|---|"]
    head += [f"| {k} | {v['model']} | {v['heldout']['accuracy']:.3f} | {v['heldout']['balanced_accuracy']:.3f} "
             f"| {v['heldout']['auc']:.3f} | {v['all_cv']['accuracy']:.3f} ± {v['all_cv']['acc_sd']:.3f} |"
             for k, v in summary.items()]
    tail = ["\n## Limitations\n",
            "- The held-out set is small (45 patients; 32 for CN vs AD with only 5 AD), so one patient moves held-out "
            "accuracy by 2-3 points. The all-patient repeated CV figure is the steadier estimate.",
            "- CN vs AD is imbalanced (always answering CN scores about 0.81), so read its balanced accuracy too.",
            "- CDR 0.5 brains are close to normal; telling them apart from CN or AD with MRI alone is the hard part.",
            "- Features come from OASIS's own FreeSurfer runs. A new scan must go through FreeSurfer (or FastSurfer) "
            "before this model can score it, and other scanners/sites will shift the measurements.",
            "- Research prototype, not for diagnosis."]
    (ROOT / "docs" / "reports" / "OASIS1_FreeSurfer_Accuracy_Report.md").write_text(
        "\n".join(lines[:1] + head + lines[1:] + tail) + "\n", encoding="utf-8")


if __name__ == "__main__":
    assert model_version(date(2026, 9, 30)) == "1.9" and model_version(date(2027, 1, 31)) == "2.1"
    main(*sys.argv[1:3])
