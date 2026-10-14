"""ADNI dementia model on FreeSurfer measurements (ADSP Phenotype Harmonization Consortium tables).

Inputs: ADSP_PHC_T1_FS (FreeSurfer volumes / thickness, ComBat-harmonised across scanners) and ADSP_PHC_DEMODX
(harmonised diagnosis 1 = CN, 2 = MCI, 3 = AD), both exported from ADNIMERGE2 with scripts/extract_adnimerge.py.
One scan per patient: the first scan that has a diagnosis. 20 % of patients are held out once (fixed seed);
model choice uses repeated 5-fold CV on the rest (same pipeline as scripts/train_oasis1_freesurfer.py).

Transfer check: a model trained on ADNI (raw, un-harmonised measurements) scores OASIS-1, a site it never saw,
the way a federated model meets a new hospital. Each site's measurements are first z-scored against that
site's own healthy controls.

usage: python scripts/train_adni_freesurfer.py ADNI_CSV_DIR OASIS_STATS_DIR OASIS1_CSV
"""
import json
import sys
from datetime import date

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from train_oasis1_freesurfer import ROOT, VERSION, load as load_oasis, run, save, scores

OUT = ROOT / "models" / "adni_freesurfer"
CORTEX = {"lhCortexVol": "vol_Left-Cerebral-Cortex", "rhCortexVol": "vol_Right-Cerebral-Cortex",
          "lhCerebralWhiteMatterVol": "vol_Left-Cerebral-White-Matter",
          "rhCerebralWhiteMatterVol": "vol_Right-Cerebral-White-Matter", "BrainSegVol": "aseg_BrainSegVol"}
ASEG_END = "CC_Anterior"  # last aseg structure column that has a ComBat version


def oasis_name(col):
    """ADSP column -> the feature name scripts/train_oasis1_freesurfer.py uses, or None if OASIS has no match."""
    if col in CORTEX:
        return CORTEX[col]
    if col.startswith(("lh_", "rh_")) and "MeanThickness" not in col:
        return col.replace("_thickness", "_thick").replace("_volume", "_gray")
    return None


def load_adni(csv_dir, combat):
    fs = pd.read_csv(f"{csv_dir}/ADSP_PHC_T1_FS.csv")
    dx = pd.read_csv(f"{csv_dir}/ADSP_PHC_DEMODX.csv")[["RID", "VISCODE2", "PHC_Diagnosis", "PHC_Sex"]]
    m = fs.merge(dx, on=["RID", "VISCODE2"])
    m = m[m.PHC_Diagnosis.isin([1, 2, 3])].sort_values(["RID", "PHC_Age_T1"]).groupby("RID").first().reset_index()
    raw = [c for c in fs.columns if c + "_combat" in fs.columns]
    aseg = raw[raw.index("Left_Lateral_Ventricle"):raw.index(ASEG_END) + 1]
    pick = lambda c: m[c + "_combat"] if combat else m[c]
    icv = pick("EstimatedTotalIntraCranialVol")
    f = {"vol_" + (c if c.startswith("CC_") else c.removeprefix("X").replace("_", "-")): pick(c) / icv for c in aseg}
    for c in raw:
        n = oasis_name(c)
        if n:
            f[n] = pick(c) / (1 if n.endswith("_thick") else icv)
    f["aseg_ICV"], f["age"], f["female"] = icv, m.PHC_Age_T1, (m.PHC_Sex == 2).astype(float)
    F = pd.DataFrame(f).dropna()
    names = sorted(F.columns)
    return m.RID.values[F.index], names, F[names].values, m.PHC_Diagnosis.values[F.index].astype(int) - 1


def heldout(rid):
    r = np.unique(rid)
    np.random.default_rng(0).shuffle(r)
    return np.isin(rid, r[:int(len(r) * 0.2)])


def site_z(X, cn):
    """Standardise each column against the site's own healthy controls."""
    return (X - X[cn].mean(0)) / (X[cn].std(0) + 1e-9)


def transfer(csv_dir, stats_dir, oasis_csv, log):
    """Train on all ADNI patients (raw measurements), score every OASIS-1 patient with a CDR."""
    rid, an, AX, ay = load_adni(csv_dir, combat=False)
    _, on, OX, cdr, _ = load_oasis(stats_dir, oasis_csv)
    common = [n for n in an if n in on and n != "female"]
    AX, OX = AX[:, [an.index(n) for n in common]], OX[:, [on.index(n) for n in common]]
    oy = np.digitize(cdr, [0.25, 0.75])  # 0 CN, 1 CDR 0.5, 2 CDR >= 1
    log(f"\n## Transfer: trained on ADNI, scored on OASIS-1 ({len(common)} shared measurements, raw not ComBat)\n")
    log("| task | normalisation | OASIS-1 patients | accuracy | balanced acc | AUC |\n|---|---|---|---|---|---|")
    res = {}
    for task, a_keep, a_y, o_keep, o_y in [
        ("CN vs AD", ay != 1, (ay == 2).astype(int), oy != 1, (oy == 2).astype(int)),
        ("CN vs impaired (MCI/CDR 0.5 + AD)", ay >= 0, (ay > 0).astype(int), oy >= 0, (oy > 0).astype(int))]:
        for norm in ("none", "site controls"):
            A, O = AX[a_keep], OX[o_keep]
            if norm != "none":
                A, O = site_z(A, a_y[a_keep] == 0), site_z(O, o_y[o_keep] == 0)
            m = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=5000)).fit(A, a_y[a_keep])
            s = scores(o_y[o_keep], m.predict_proba(O))
            res[f"{task} / {norm}"] = s
            log(f"| {task} | {norm} | {o_keep.sum()} | {s['accuracy']:.3f} | {s['balanced_accuracy']:.3f} "
                f"| {s['auc']:.3f} |")
    return res


def main(csv_dir, stats_dir, oasis_csv):
    rid, names, X, y = load_adni(csv_dir, combat=True)
    test = heldout(rid)
    lines = []
    log = lambda s: (print(s, flush=True), lines.append(s))
    log(f"# ADNI FreeSurfer model v{VERSION}: accuracy report\n\nTrained {date.today()}. {len(y)} ADNI patients "
        f"(first diagnosed scan each; CN {np.sum(y == 0)}, MCI {np.sum(y == 1)}, AD {np.sum(y == 2)}), "
        f"{X.shape[1]} features (ComBat-harmonised FreeSurfer volumes / ICV, cortical thickness, age, sex). "
        f"Held-out: {test.sum()} patients, never used for training or model choice.")
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    for task, keep, yy, cls, key in [
        ("CN vs AD (MCI left out)", y != 1, (y == 2).astype(int), ["CN", "AD"], "cn_vs_ad"),
        ("CN vs impaired (MCI + AD)", y >= 0, (y > 0).astype(int), ["CN", "Impaired"], "cn_vs_impaired"),
        ("CN / MCI / AD", y >= 0, y, ["CN", "MCI", "AD"], "3class"),
    ]:
        best, model, s, cvs, allcv, feats, baseline = run(task, X[keep], yy[keep], test[keep], cls, log, names)
        summary[key] = {"model": best, "heldout": s, "dev_cv": cvs, "all_cv": allcv, "logreg_baseline": baseline}
        summary[key]["file"] = save(model, feats, cls, OUT / f"model_{key}").name
    summary["transfer_to_oasis1"] = transfer(csv_dir, stats_dir, oasis_csv, log)
    (OUT / "summary.json").write_text(json.dumps({"version": VERSION, "trained": str(date.today())} | summary,
                                                 indent=2))
    head = ["## Summary\n", "| task | model | held-out accuracy | held-out balanced acc | held-out AUC "
            "| all-patient CV accuracy |", "|---|---|---|---|---|---|"]
    head += [f"| {k} | {v['model']} | {v['heldout']['accuracy']:.3f} | {v['heldout']['balanced_accuracy']:.3f} "
             f"| {v['heldout']['auc']:.3f} | {v['all_cv']['accuracy']:.3f} ± {v['all_cv']['acc_sd']:.3f} |"
             for k, v in summary.items() if k != "transfer_to_oasis1"]
    head += ["\nThe saved model per task is the one chosen by CV (file in models/adni_freesurfer/). For comparison, "
             "the best logistic regression on the same held-out patients:\n",
             "| task | model | held-out accuracy | held-out balanced acc | held-out AUC |", "|---|---|---|---|---|"]
    head += [f"| {k} | {v['logreg_baseline']['model']} | {v['logreg_baseline']['heldout']['accuracy']:.3f} "
             f"| {v['logreg_baseline']['heldout']['balanced_accuracy']:.3f} | {v['logreg_baseline']['heldout']['auc']:.3f} |"
             for k, v in summary.items() if k != "transfer_to_oasis1"]
    tail =["\n## Limitations\n",
            "- ComBat harmonisation was fitted by ADSP-PHC on all ADNI scans, test patients included; the raw "
            "(un-harmonised) transfer table above is free of that.",
            "- ADNI diagnoses come from clinical assessment that includes cognitive tests, so MCI vs CN is partly "
            "a cognitive distinction that structural MRI can only partly see.",
            "- One scan per patient; later visits are not used.",
            "- A new scan must go through FreeSurfer (or FastSurfer) before this model can score it.",
            "- ADNI participant data stays under the ADNI data use agreement: only aggregate results and model "
            "weights are in this repository.",
            "- Research prototype, not for diagnosis."]
    (ROOT / "docs" / "reports" / "ADNI_FreeSurfer_Accuracy_Report.md").write_text(
        "\n".join(lines[:1] + head + lines[1:] + tail) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:4])
