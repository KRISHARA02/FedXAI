"""Predict CN / MCI / AD from one patient visit's MRI with the trained model in models/mri/.

Input, one visit per argument: a DICOM folder or .zip (every series inside is used, any sequence type), a NIfTI
file (.nii / .nii.gz, assumed T1 unless --family), or an OASIS raw Analyze .hdr (its .img next to it).
Pipeline = training pipeline: volume -> 80^3 cube -> affine registration to the template -> brain mask ->
atlas-region features -> per-family z-score -> logistic regression (scripts/train_adni_mri.py, README section 7).

  python scripts/predict_mri.py VISIT [VISIT ...] [--labels truth.csv] [--csv out.csv]

--labels: CSV with columns `scan,diagnosis` (scan = the argument as given, diagnosis = CN / MCI / AD) to check
the predictions: prints accuracy and the confusion matrix.

Research prototype: 42 % accuracy on 3 classes, 67 % CN vs AD on held-out patients. Not for diagnosis.
Needs numpy, scipy, nibabel, pydicom, SimpleITK.
"""

import argparse
import csv
import io
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import train_adni_mri as t  # noqa: E402


def dicom_series(path):
    """{series uid: (zip or None, [files], description)} for a DICOM folder or zip."""
    import pydicom
    p = Path(path)
    if p.suffix.lower() == ".zip":
        z = zipfile.ZipFile(p)
        names, read, zp = [n for n in z.namelist() if not n.endswith("/")], z.read, str(p)
    else:
        names, read, zp = [str(f) for f in p.rglob("*") if f.is_file()], (lambda f: Path(f).read_bytes()), None
    series = {}
    for n in names:
        try:
            d = pydicom.dcmread(io.BytesIO(read(n)), stop_before_pixels=True, force=True)
            uid = str(d.SeriesInstanceUID)
        except Exception:
            continue  # not a DICOM file
        series.setdefault(uid, (zp, [], str(d.get("SeriesDescription", "unknown")).replace(" ", "_")))[1].append(n)
    return series


def load_visit(path, family):
    """-> list of (80^3 cube, family name, series description)."""
    import nibabel as nib
    p = Path(path)
    name = p.name.lower()
    if name.endswith(".hdr"):  # OASIS raw Analyze: header orientation unusable, use the calibrated transform
        return [(t._oasis_volume((p.read_bytes(), p.with_suffix(".img").read_bytes())), "T1", p.stem)]
    if name.endswith((".nii", ".nii.gz")):
        im = nib.as_closest_canonical(nib.load(str(p)))  # RAS+
        v = np.asarray(im.dataobj, dtype=np.float32).squeeze()[::-1, ::-1, :]  # -> x left, y posterior, z superior
        return [(t.fit_cube(np.ascontiguousarray(v), np.array(im.header.get_zooms()[:3])), family, p.name)]
    out = []
    for zp, files, desc in dicom_series(p).values():
        cube, _ = t.to_volume((zp, files))
        if cube is not None:
            out.append((cube, t.family(desc), desc))
    if not out:
        raise SystemExit(f"{path}: no readable DICOM series / NIfTI / Analyze image found")
    return out


def predict(path, m, template, family="T1"):
    series = load_visit(path, family)
    mask = np.load(t.MODEL_DIR / "brain_mask.npy")
    box = tuple(slice(max(a.min() - 2, 0), a.max() + 3) for a in np.nonzero(mask))
    crops, metrics = [], []
    for cube, _, _ in series:
        reg, mi = t._register((cube, template))
        crops.append((reg[box] * mask[box]).astype(np.float16)); metrics.append(mi)
    F, names = t.region_features(np.stack(crops))
    kc = m["region_cols"]
    fams = list(m["families"])
    row = defaultdict(list)
    for (cube, fam, desc), f, mi in zip(series, F, metrics):
        if mi == 0:
            continue  # registration failed (blank series): skipped, as it carries no anatomy
        k = fams.index(fam)
        if np.isnan(m["family_mean"][k]).all():
            continue  # sequence type never seen in training
        z = (f[kc] - m["family_mean"][k]) / m["family_sd"][k]
        for j, rn in enumerate(m["region_names"]):
            row[f"{fam}_{rn}"].append(z[j])
    x = np.array([np.mean(row[c]) if row[c] else np.nan for c in m["columns"]])
    if np.isnan(x).all():
        raise SystemExit(f"{path}: no series could be registered")
    x = np.where(np.isnan(x), m["impute"], x)
    logits = ((x - m["mean"]) / m["scale"]) @ m["coef"].T + m["intercept"]
    p = np.exp(logits - logits.max()); p /= p.sum()
    used = sum(mi != 0 for mi in metrics)
    quality = "good" if np.median(metrics) < -0.6 else "fair" if np.median(metrics) < -0.4 else "poor"
    return p, used, len(series), quality


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("visits", nargs="+")
    ap.add_argument("--labels", help="CSV scan,diagnosis to check predictions against")
    ap.add_argument("--csv", help="write predictions here")
    ap.add_argument("--family", default="T1", choices=t.FAMILIES, help="sequence type of NIfTI inputs")
    a = ap.parse_args()
    m = dict(np.load(t.MODEL_DIR / "image_model.npz"))
    template = np.load(t.MODEL_DIR / "template.npy")
    truth = {}
    if a.labels:
        with open(a.labels) as f:
            truth = {r["scan"]: r["diagnosis"].strip().upper() for r in csv.DictReader(f)}
    classes, rows = list(m["classes"]), []
    for v in a.visits:
        p, used, n, quality = predict(v, m, template, a.family)
        pred = classes[int(p.argmax())]
        rows.append({"scan": v, "prediction": pred, **{f"p_{c}": round(float(q), 3) for c, q in zip(classes, p)},
                     "series_used": f"{used}/{n}", "registration": quality, "truth": truth.get(v, "")})
        mark = "" if v not in truth else ("  correct" if truth[v] == pred else f"  WRONG (truth {truth[v]})")
        print(f"{v}: {pred}  p(CN, MCI, AD) = {', '.join(f'{q:.2f}' for q in p)}  "
              f"series {used}/{n}, registration {quality}{mark}", flush=True)
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
    checked = [r for r in rows if r["truth"] in classes]
    if checked:
        yy = [classes.index(r["truth"]) for r in checked]; pp = [classes.index(r["prediction"]) for r in checked]
        cm = np.zeros((3, 3), int)
        for a_, b_ in zip(yy, pp):
            cm[a_, b_] += 1
        rec = [cm[k, k] / cm[k].sum() for k in range(3) if cm[k].sum()]
        print(f"\n{len(checked)} checked: accuracy {np.mean(np.array(yy) == np.array(pp)):.3f}, "
              f"balanced accuracy {np.mean(rec):.3f}")
        print("confusion (rows = truth CN/MCI/AD, cols = predicted):\n" + str(cm))


if __name__ == "__main__":
    main()
