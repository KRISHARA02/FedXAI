"""MRI CN / MCI / AD pipeline on raw ADNI DICOM downloads + OASIS-2 (see README section 7, "MRI image model").

prep:       streams Collected_Images_MRI_*.zip (never extracted). EVERY series (T1, FLAIR, T2*, T2/PD, field map,
            hippocampus, localizer...) becomes one SIZE^3 volume tagged with its sequence family, labelled with
            the DXSUM diagnosis nearest the scan date. Windows venv (pydicom).
register:   affine registration of every volume to a study template (WSL, SimpleITK). The brain mask and region
            atlas come from one FastSurfer run on the template (brain_mask.npy, template_atlas.npy).
prep_oasis: streams OASIS-2 (--release 2, OAS2_RAW_PART*) or OASIS-1 (--release 1, cross-sectional discs) T1
            scans, labels from CDR (WSL); then run register.
cv:         patients are split once per dataset: TEST_FRAC held out untouched, the rest go to patient-level
            k-fold CV; writes predictions + an error breakdown. --model feat (region features) or cnn.
test:       trains on all dev patients, scores the held-out test patients once.
The final model (image features per visit, + FreeSurfer if available) is scripts/final_adni_model.py.

  python scripts/train_adni_mri.py prep
  python scripts/train_adni_mri.py register
  python scripts/train_adni_mri.py prep_oasis
  python scripts/train_adni_mri.py cv   [--model feat|cnn] [--epochs 30] [--tag v1]
  python scripts/train_adni_mri.py test [--model feat|cnn] [--epochs 30] [--tag v1]
"""

import argparse
import csv
import io
import re
import json
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "Dataset" / "ADNI"
EXP = ROOT / "experiments" / "adni_mri"  # scan caches + reports (git-ignored: study data)
MODEL_DIR = ROOT / "models" / "mri"  # template, brain mask, atlas, trained model (in git)
SIZE, TEST_FRAC, FOLDS = 80, 0.2, 4
CLASSES = ["CN", "MCI", "AD"]  # DXSUM DIAGNOSIS 1/2/3
FAMILIES = ["T1", "FLAIR", "T2STAR", "T2PD", "FIELDMAP", "HIPPO", "LOCALIZER", "OTHER"]


def family(desc):
    d = desc.upper()
    for fam, keys in [("LOCALIZER", ["LOCALIZER", "SURVEY", "SCOUT", "3-PL", "CALIBRATION", "SMARTBRAIN"]),
                      ("FIELDMAP", ["FIELD", "AVERAGE_DC"]), ("HIPPO", ["HIPPO"]), ("FLAIR", ["FLAIR"]),
                      ("T1", ["RAGE", "SPGR", "3DTFE"]), ("T2STAR", ["STAR", "GRE"]),
                      ("T2PD", ["T2", "PD", "TSE", "FSE"])]:
        if any(k in d for k in keys):
            return fam
    return "OTHER"


def labels():
    z = zipfile.ZipFile(DATA / "Tables_05Oct2026.zip")
    name = next(n for n in z.namelist() if "DXSUM" in n)
    dx = defaultdict(list)
    for r in csv.DictReader(io.TextIOWrapper(z.open(name), encoding="utf-8")):
        if r["DIAGNOSIS"] in ("1", "2", "3") and r["EXAMDATE"]:
            dx[r["PTID"]].append((date.fromisoformat(r["EXAMDATE"]), int(r["DIAGNOSIS"]) - 1))
    return dx


def all_series():
    out = {}
    for zp in sorted(DATA.glob("Collected_Images_MRI_*.zip")):
        for n in zipfile.ZipFile(zp).namelist():
            p = n.split("/")
            if len(p) == 6 and n.endswith(".dcm"):
                out.setdefault((str(zp), p[1], p[3][:10], p[2], p[4]), []).append(n)
    return out


def to_volume(job):
    """Any DICOM series -> (SIZE^3 float16, meta). Largest same-geometry stack, one image per slice position.
    job = (zip path, member names) or (None, file paths on disk)."""
    import pydicom
    zp, files = job
    read = zipfile.ZipFile(zp).read if zp else (lambda f: Path(f).read_bytes())
    ds = [pydicom.dcmread(io.BytesIO(read(f)), force=True) for f in files]
    ds = [d for d in ds if "PixelData" in d]
    mag = [d for d in ds if not {"P", "PHASE", "PHA"} & set(map(str, d.get("ImageType", [])))]
    ds = mag or ds  # field maps / multi-echo GRE: magnitude, not phase
    meta = {"manufacturer": str(ds[0].get("Manufacturer", "?")).split()[0].upper() if ds else "?",
            "tesla": round(float(ds[0].get("MagneticFieldStrength", 0) or 0), 1) if ds else 0, "files": len(files)}
    if not ds:
        return None, meta
    if len(ds) == 1 and int(ds[0].get("NumberOfFrames", 1)) > 1:  # enhanced multi-frame: as stored
        v, sp, oriented = ds[0].pixel_array.astype(np.float32).transpose(1, 2, 0), np.ones(3), False
    else:
        groups = defaultdict(list)  # 3-plane localizers / mixed matrices -> keep the biggest consistent stack
        for d in ds:
            o = tuple(np.round(np.array(d.get("ImageOrientationPatient", [1, 0, 0, 0, 1, 0]), float), 1))
            groups[(d.Rows, d.Columns, o)].append(d)
        ds = max(groups.values(), key=len)
        oriented = "ImagePositionPatient" in ds[0] and "ImageOrientationPatient" in ds[0]
        if oriented:
            row, col = np.array(ds[0].ImageOrientationPatient, float).reshape(2, 3)
            normal = np.cross(row, col)
            pos = lambda d: round(float(np.dot(normal, np.array(d.ImagePositionPatient, float))), 2)
            ds.sort(key=lambda d: (pos(d), float(d.get("EchoTime", 0) or 0)))
            seen, uniq = set(), []
            for d in ds:  # multi-echo / magnitude+phase: first image at each position
                if pos(d) not in seen:
                    seen.add(pos(d)); uniq.append(d)
            ds = uniq
            gaps = np.diff([pos(d) for d in ds])
            sp = [float(ds[0].PixelSpacing[0]), float(ds[0].PixelSpacing[1]), float(np.median(gaps)) if len(gaps) else 1.0]
        else:
            ds.sort(key=lambda d: int(d.get("InstanceNumber", 0) or 0))
            sp = [1.0, 1.0, 1.0]
        v = np.stack([d.pixel_array.astype(np.float32) for d in ds], -1)
        if v.ndim > 3:  # RGB / odd pixel layouts
            v = v.mean(axis=tuple(range(2, v.ndim - 1)))
        sp = np.array(sp)
        if oriented:  # array axes (col dir, row dir, normal) -> patient x, y, z
            dirs = [col, row, normal]
            axes = [int(np.argmax(np.abs(d))) for d in dirs]
            if sorted(axes) == [0, 1, 2]:
                for i, d in enumerate(dirs):
                    if d[axes[i]] < 0:
                        v = np.flip(v, i)
                order = np.argsort(axes)
                v, sp = v.transpose(order), sp[order]
    meta["slices"] = int(v.shape[2])
    return fit_cube(v, sp), meta


def fit_cube(v, sp):
    """(x=left, y=posterior, z=superior) array + mm spacing -> isotropic SIZE^3 float16, 1st-99.5th pct -> 0..1."""
    from scipy.ndimage import zoom
    sp = np.where(np.asarray(sp, float) > 0, sp, 1.0)
    ext = np.array(v.shape) * sp
    v = zoom(v, np.maximum(sp * SIZE / ext.max(), 1e-3), order=1)
    v = np.pad(v, [((SIZE - s) // 2, SIZE - s - (SIZE - s) // 2) for s in np.minimum(v.shape, SIZE)])[:SIZE, :SIZE, :SIZE]
    fg = v[v > 0]
    lo, hi = np.percentile(fg, [1, 99.5]) if fg.size else (0, 1)
    return np.clip((v - lo) / (hi - lo + 1e-6), 0, 1).astype(np.float16)


def prep():
    dx, ser = labels(), all_series()
    keys = list(ser)
    print(f"{len(keys)} series, {sum(map(len, ser.values()))} DICOM files", flush=True)
    EXP.mkdir(parents=True, exist_ok=True)
    x = np.lib.format.open_memmap(EXP / "x.npy", "w+", np.float16, (len(keys), SIZE, SIZE, SIZE))
    rows = []
    with ProcessPoolExecutor(10) as ex:
        for i, (k, (v, meta)) in enumerate(zip(keys, ex.map(to_volume, [(k[0], ser[k]) for k in keys], chunksize=1))):
            zp, subj, d, desc, sid = k
            hits = sorted((abs((e - date.fromisoformat(d)).days), y) for e, y in dx.get(subj, []))
            later = [y for e, y in dx.get(subj, []) if e > date.fromisoformat(d)]
            x[i] = v if v is not None else 0
            rows.append({"i": i, "subject": subj, "date": d, "series": desc, "series_id": sid,
                         "family": family(desc), "ok": v is not None,
                         "label": hits[0][1] if hits else -1, "label_gap_days": hits[0][0] if hits else -1,
                         "converts_later": bool(hits) and any(y > hits[0][1] for y in later), **meta})
            if i % 100 == 0:
                print(f"  {i}/{len(keys)}", flush=True)
    x.flush()
    with open(EXP / "meta.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
    bad = [r for r in rows if not r["ok"]]
    print(f"done: {len(rows) - len(bad)} volumes, {len(bad)} unreadable, "
          f"{sum(r['label'] < 0 for r in rows)} series without any diagnosis")


# ---------------------------------------------------------------- OASIS-2 (WSL): extra patients, T1 only
# Analyze .hdr/.img in OAS2_RAW_PART*.tar.gz, streamed. Header orientation is wrong (scans are sagittal); the
# array transform below scored best of all 16 axis/flip options when registered to the ADNI template
# (experiments/oasis_orient.py). Left-right stays ambiguous (mirror scored 2nd, brains are near-symmetric).
OASIS_PERM, OASIS_FLIP = (2, 0, 1), (0, 1, 0)
CDR_TO_CLASS = {0.0: 0, 0.5: 1, 1.0: 2, 2.0: 2}  # CDR 0 -> CN, 0.5 -> MCI (very mild), >=1 -> AD


def _oasis_volume(args):
    import nibabel as nib
    hdr, img = args
    im = nib.AnalyzeImage.from_file_map({"header": nib.FileHolder(fileobj=io.BytesIO(hdr)),
                                         "image": nib.FileHolder(fileobj=io.BytesIO(img))})
    v = np.asarray(im.dataobj).squeeze().astype(np.float32).transpose(OASIS_PERM)
    for i, f in enumerate(OASIS_FLIP):
        if f:
            v = np.flip(v, i)
    return fit_cube(np.ascontiguousarray(v), np.array(im.header.get_zooms()[:3])[list(OASIS_PERM)])


OASIS = {  # release -> (archives, demographics csv made by scripts/xlsx_to_csv.py, cache suffix, source name)
    "2": ("OAS2_RAW_PART*.tar.gz", "oasis_demographics.csv", "_oasis", "OASIS"),
    "1": ("oasis_cross-sectional_disc*.tar.gz", "oasis1_demographics.csv", "_oasis1", "OASIS1"),
}


def oasis_labels(release):
    """{MRI ID: (subject, visit no., CDR)}; OASIS-1 rescans (MR2) take the CDR of the same person's MR1."""
    rows = list(csv.DictReader(open(ROOT / "experiments" / OASIS[release][1])))
    if release == "2":
        return {r["MRI ID"]: (r["Subject ID"], int(r["Visit"]), r["CDR"]) for r in rows}
    out = {r["ID"]: (r["ID"][:9], 1, r["CDR"]) for r in rows}
    for mri, (s, _, cdr) in list(out.items()):
        out.setdefault(f"{s}_MR2", (s, 2, cdr))
    return out


def prep_oasis(release="2"):
    """Stream one OASIS release (T1 raw Analyze scans, both releases use the same scanner protocol + orientation)
    into x<suffix>.npy / meta<suffix>.csv. Scans without a CDR (OASIS-1 young controls) are skipped: no label."""
    import tarfile
    pattern, _, suffix, source = OASIS[release]
    lab = oasis_labels(release)
    by_subj = defaultdict(list)
    for s, v, c in lab.values():
        if c != "":
            by_subj[s].append((v, float(c)))
    rows, futs = [], []
    with ProcessPoolExecutor(10) as ex:
        for part in sorted((ROOT.parent / "Dataset").glob(pattern), key=lambda p: int(re.findall(r"\d+", p.name)[-1])):
            tf, pending = tarfile.open(part, "r|gz"), {}  # streamed: never extracted to disk
            for m in tf:
                if not m.isfile() or "/RAW/" not in m.name or "mpr-" not in m.name or not m.name.endswith((".hdr", ".img")):
                    continue
                key, ext = m.name.rsplit(".", 1)  # .../OAS2_0001_MR1/RAW/mpr-1.nifti , hdr|img
                pending.setdefault(key, {})[ext] = tf.extractfile(m).read()
                if len(pending[key]) < 2:
                    continue
                pair = pending.pop(key)
                mri = key.split("/")[-3]
                if mri not in lab or lab[mri][2] == "":
                    continue
                subj, visit, cdr = lab[mri][0], lab[mri][1], float(lab[mri][2])
                while sum(not f.done() for f in futs) > 20:  # bound memory: each pair is ~33 MB
                    futs[[not f.done() for f in futs].index(True)].result()
                futs.append(ex.submit(_oasis_volume, (pair["hdr"], pair["img"])))
                series = re.search(r"mpr-\d+", key).group()
                rows.append({"subject": subj, "date": mri, "series": series, "series_id": f"{mri}_{series}",
                             "family": "T1", "ok": True, "label": CDR_TO_CLASS[cdr], "label_gap_days": 0,
                             "converts_later": any(v > visit and c > cdr for v, c in by_subj[subj]),
                             "manufacturer": "SIEMENS", "tesla": 1.5, "files": 1, "slices": 128})
                if len(rows) % 100 == 0:
                    print(f"  {part.name}: {len(rows)} scans", flush=True)
        x = np.stack([f.result() for f in futs])
    np.save(EXP / f"x{suffix}.npy", x)
    with open(EXP / f"meta{suffix}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["i"] + list(rows[0])); w.writeheader()
        w.writerows({"i": i, **r} for i, r in enumerate(rows))
    print(f"{source}: {len(rows)} scans, {len({r['subject'] for r in rows})} patients, "
          f"{len({r['date'] for r in rows})} visits, classes {np.bincount([r['label'] for r in rows], minlength=3)}")


# ---------------------------------------------------------------- registration (WSL, SimpleITK)
# Unaligned whole-head volumes left the CNN at chance (cv_v1). Every series is affinely registered (Mattes mutual
# information, so FLAIR/T2/etc. align to a T1 target too) to a study template, then masked + cropped to the brain.
REF_INDEX = 63  # row in meta.csv: a clean CN GE 1.5T MP-RAGE, pass-1 registration target


def _register(args):
    import SimpleITK as sitk
    vol, fixed_arr = args
    fixed = sitk.GetImageFromArray(fixed_arr.astype(np.float32))
    moving = sitk.GetImageFromArray(vol.astype(np.float32))
    fg = lambda a: max((a > 0.1).sum(), 1)
    try:  # blank series (empty localizer) -> moments of zero mass
        tx = sitk.Similarity3DTransform(sitk.CenteredTransformInitializer(
            fixed, moving, sitk.Similarity3DTransform(), sitk.CenteredTransformInitializerFilter.MOMENTS))
    except RuntimeError:
        return np.zeros_like(vol), 0.0
    tx.SetScale(float((fg(vol) / fg(fixed_arr)) ** (1 / 3)))  # head-size guess; moments init has no scale
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(32)
    # fixed seed + one thread: the same scan always registers the same way (seed 0 = wall clock in SimpleITK,
    # which made predictions on the same scan differ between runs)
    sitk.ProcessObject_SetGlobalDefaultNumberOfThreads(1)
    reg.SetMetricSamplingStrategy(reg.RANDOM); reg.SetMetricSamplingPercentage(0.2, 12345)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(1.0, 1e-4, 200)
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel([4, 2, 1]); reg.SetSmoothingSigmasPerLevel([2, 1, 0])
    try:
        reg.SetInitialTransform(tx, inPlace=True); reg.Execute(fixed, moving)
        aff = sitk.AffineTransform(3); aff.SetCenter(tx.GetCenter())
        aff.SetMatrix(tx.GetMatrix()); aff.SetTranslation(tx.GetTranslation())
        reg.SetInitialTransform(aff, inPlace=True); reg.SetShrinkFactorsPerLevel([2, 1]); reg.SetSmoothingSigmasPerLevel([1, 0])
        reg.Execute(fixed, moving)
        out = sitk.GetArrayFromImage(sitk.Resample(moving, fixed, aff, sitk.sitkLinear, 0.0))
        return out.astype(np.float16), float(reg.GetMetricValue())
    except RuntimeError:
        return np.zeros_like(vol), 0.0


def register_all(template, x, out_path, workers=12):
    out = np.lib.format.open_memmap(out_path, "w+", np.float16, x.shape)
    metric = np.zeros(len(x))
    with ProcessPoolExecutor(workers) as ex:
        jobs = ((x[i], template) for i in range(len(x)))
        for i, (v, m) in enumerate(ex.map(_register, jobs, chunksize=4)):
            out[i], metric[i] = v, m
            if i % 200 == 0:
                print(f"  registered {i}/{len(x)}", flush=True)
    out.flush()
    return out, metric


def register():
    """pass 1 -> single reference; template = mean of registered T1s; pass 2 -> template. Writes xr.npy."""
    with open(EXP / "meta.csv") as f:
        meta = list(csv.DictReader(f))
    x = np.load(EXP / "x.npy", mmap_mode="r")
    if not (MODEL_DIR / "template.npy").exists():
        t1 = [i for i, m in enumerate(meta) if m["family"] == "T1"]
        r1, _ = register_all(x[REF_INDEX].astype(np.float32), x[t1], EXP / "tmp_t1.npy")
        np.save(MODEL_DIR / "template.npy", np.mean(r1, 0, dtype=np.float32))
        del r1
        (EXP / "tmp_t1.npy").unlink()
    template = np.load(MODEL_DIR / "template.npy")
    for suffix in ["", "_oasis", "_oasis1"]:
        if (EXP / f"x{suffix}.npy").exists():
            xr, metric = register_all(template, np.load(EXP / f"x{suffix}.npy", mmap_mode="r"), EXP / f"xr{suffix}.npy")
            np.save(EXP / f"reg_metric{suffix}.npy", metric)
            print(f"x{suffix}: MI median {np.median(metric):.3f}, failed {(metric == 0).sum()}", flush=True)
    print(f"done; MI metric median {np.median(metric):.3f}, failed {(metric == 0).sum()}")


# ---------------------------------------------------------------- training (WSL / CUDA)

def load():
    with open(EXP / "meta.csv") as f:
        meta = list(csv.DictReader(f))
    for m in meta:
        m["source"] = "ADNI"
    if (EXP / "xr.npy").exists():  # registered to template, masked + cropped to the brain
        mask = np.load(MODEL_DIR / "brain_mask.npy")
        box = tuple(slice(max(a.min() - 2, 0), a.max() + 3) for a in np.nonzero(mask))
        crop = lambda p: (np.load(p, mmap_mode="r")[(slice(None),) + box] * mask[box]).astype(np.float16)
        x, reg = crop(EXP / "xr.npy"), np.load(EXP / "reg_metric.npy")
        for _, _, suffix, source in OASIS.values():  # OASIS-2, OASIS-1 patients appended after ADNI
            if not (EXP / f"xr{suffix}.npy").exists():
                continue
            with open(EXP / f"meta{suffix}.csv") as f:
                mo = list(csv.DictReader(f))
            for m in mo:
                m["source"] = source; m["i"] = str(int(m["i"]) + len(meta))
            meta += mo
            x = np.concatenate([x, crop(EXP / f"xr{suffix}.npy")])
            reg = np.concatenate([reg, np.load(EXP / f"reg_metric{suffix}.npy")])
        for m, r in zip(meta, reg):  # Mattes MI is negative; closer to 0 = worse alignment
            m["registration"] = "failed" if r == 0 else "good" if r < -0.6 else "fair" if r < -0.4 else "poor"
    else:
        x = np.load(EXP / "x.npy")  # ~2.4 GB float16, fits in RAM
    use = np.array([m["ok"] == "True" and int(m["label"]) >= 0 for m in meta])
    return x, meta, use


def split(meta, use):
    """Per source, so adding OASIS leaves the ADNI test patients exactly as before."""
    test, fold = set(), {}
    for src in ("ADNI", "OASIS", "OASIS1"):
        subs = sorted({m["subject"] for m, u in zip(meta, use) if u and m.get("source", "ADNI") == src})
        rng = np.random.default_rng(0)
        rng.shuffle(subs)
        t = subs[:int(len(subs) * TEST_FRAC)]
        test |= set(t)
        fold.update({s: i % FOLDS for i, s in enumerate(subs[len(t):])})
    return test, fold


def make_model():
    import torch
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            def block(i, o):
                return nn.Sequential(nn.Conv3d(i, o, 3, padding=1), nn.BatchNorm3d(o), nn.ReLU(),
                                     nn.Conv3d(o, o, 3, padding=1), nn.BatchNorm3d(o), nn.ReLU(),
                                     nn.MaxPool3d(2))
            # registered brains: keep a coarse spatial grid (WHERE atrophy is), not one global average
            self.f = nn.Sequential(block(1, 16), block(16, 32), block(32, 64), nn.Conv3d(64, 8, 1), nn.ReLU(),
                                   nn.AdaptiveAvgPool3d((4, 5, 5)), nn.Flatten())
            self.fam = nn.Embedding(len(FAMILIES), 16)
            self.head = nn.Sequential(nn.Dropout(0.4), nn.Linear(8 * 4 * 5 * 5 + 16, 3))

        def forward(self, v, fam):
            return self.head(torch.cat([self.f(v), self.fam(fam)], 1))
    return Net()


def fit_predict(x, y, fam, tr, te, epochs, log=""):
    """Train on indices tr, return softmax for indices te."""
    import torch
    import torch.nn as nn
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    model = make_model().to(dev)
    w = torch.tensor(len(tr) / (3 * np.bincount(y[tr], minlength=3).clip(1)), dtype=torch.float32, device=dev)
    loss_fn = nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=epochs * (len(tr) // 8 + 1))
    scaler = torch.amp.GradScaler()

    def batches(ii, bs, aug=False):
        for b in range(0, len(ii), bs):
            j = np.sort(ii[b:b + bs])
            v = torch.from_numpy(x[j].astype(np.float32)).unsqueeze(1).to(dev)
            if aug:
                if rng.random() < 0.5:
                    v = v.flip(2)
                v = torch.roll(v, tuple(int(s) for s in rng.integers(-4, 5, 3)), (2, 3, 4))
                v = v * float(rng.uniform(0.9, 1.1)) + float(rng.uniform(-0.05, 0.05))
            yield v, torch.from_numpy(fam[j]).to(dev), torch.from_numpy(y[j]).to(dev), j

    for ep in range(epochs):
        model.train(); tot = 0
        for v, f, t, _ in batches(rng.permutation(tr), 8, aug=True):
            opt.zero_grad()
            with torch.autocast(dev.type, dtype=torch.float16):
                loss = loss_fn(model(v, f), t)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * len(t)
        print(f"  {log} epoch {ep + 1}/{epochs} train loss {tot / len(tr):.3f}", flush=True)
    model.eval(); out = {}
    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.float16):
        for v, f, _, j in batches(te, 8):
            p = (model(v, f).float().softmax(1) + model(v.flip(2), f).float().softmax(1)) / 2  # flip TTA
            out.update(zip(j, p.cpu().numpy()))
    return np.stack([out[i] for i in te]), model


def report(meta, idx, prob, name):
    """Per-series + per-session predictions and an error breakdown, written to EXP/<name>_*."""
    from sklearn.metrics import classification_report, confusion_matrix
    rows = []
    for i, p in zip(idx, prob):
        m = dict(meta[i]); m.update(pred=CLASSES[int(p.argmax())], true=CLASSES[int(m["label"])],
                                    **{f"p_{c}": round(float(q), 3) for c, q in zip(CLASSES, p)})
        m["correct"] = m["pred"] == m["true"]; rows.append(m)
    with open(EXP / f"{name}_series.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
    ses = defaultdict(list)
    for r, p in zip(rows, prob):
        ses[(r["subject"], r["date"])].append((r, p))
    srows = []
    for (s, d), items in ses.items():
        p = np.mean([p for _, p in items], 0); r = items[0][0]
        srows.append({"subject": s, "date": d, "true": r["true"], "pred": CLASSES[int(p.argmax())],
                      "series": len(items), "manufacturer": r["manufacturer"], "tesla": r["tesla"],
                      "label_gap_days": r["label_gap_days"], "converts_later": r["converts_later"],
                      **{f"p_{c}": round(float(q), 3) for c, q in zip(CLASSES, p)}})
        srows[-1]["correct"] = srows[-1]["pred"] == srows[-1]["true"]
    with open(EXP / f"{name}_sessions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, srows[0].keys()); w.writeheader(); w.writerows(srows)

    lines = [f"== {name}: {len(rows)} series, {len(srows)} sessions"]
    for lvl, rr in [("series", rows), ("session", srows)]:
        t = [CLASSES.index(r["true"]) for r in rr]; p = [CLASSES.index(r["pred"]) for r in rr]
        wrong = sum(a != b for a, b in zip(t, p))
        bacc = np.mean([np.mean([b == k for a, b in zip(t, p) if a == k]) for k in range(3) if k in t])
        lines += [f"\n-- {lvl}: {wrong}/{len(rr)} wrong, accuracy {1 - wrong / len(rr):.3f}, balanced acc {bacc:.3f}",
                  classification_report(t, p, labels=[0, 1, 2], target_names=CLASSES, digits=3, zero_division=0),
                  "confusion (rows=true CN/MCI/AD):\n" + str(confusion_matrix(t, p, labels=[0, 1, 2]))]

    def by(rr, key, fn=lambda r, k: r[k]):
        g = defaultdict(lambda: [0, 0])
        for r in rr:
            g[fn(r, key)][0] += 1; g[fn(r, key)][1] += not r["correct"]
        return "\n".join(f"   {str(k):<14} {n:5d}  wrong {e:4d}  ({e / n:.0%})" for k, (n, e) in sorted(g.items(), key=lambda kv: -kv[1][0]))
    gap = lambda r, k: "<=30d" if int(r[k]) <= 30 else "<=180d" if int(r[k]) <= 180 else ">180d"
    lines += ["\n-- why wrong: error rate by factor (series level)",
              " sequence family:\n" + by(rows, "family"), " true class:\n" + by(rows, "true"),
              *([" registration quality:\n" + by(rows, "registration")] if "registration" in rows[0] else []),
              " manufacturer:\n" + by(rows, "manufacturer"), " field strength (T):\n" + by(rows, "tesla"),
              " label gap:\n" + by(rows, "label_gap_days", gap),
              " slices:\n" + by(rows, "slices", lambda r, k: "<10" if int(r[k]) < 10 else "<40" if int(r[k]) < 40 else ">=40"),
              " patient later converts (MCI->AD etc):\n" + by(rows, "converts_later"),
              " true->pred mistakes (session level):\n" + by([r for r in srows if not r["correct"]], "x",
                                                          lambda r, k: f"{r['true']}->{r['pred']}")]
    conf = sorted((r for r in srows if not r["correct"]), key=lambda r: -max(float(r[f"p_{c}"]) for c in CLASSES))[:10]
    lines.append("\n-- most confident wrong sessions:\n" + "\n".join(
        f"   {r['subject']} {r['date']} true {r['true']} pred {r['pred']} "
        f"p=({r['p_CN']},{r['p_MCI']},{r['p_AD']}) gap {r['label_gap_days']}d converts {r['converts_later']}" for r in conf))
    text = "\n".join(lines)
    (EXP / f"{name}_report.txt").write_text(text)
    print(text)


# ---------------------------------------------------------------- region features (cv_v3+)
# The from-scratch CNN could not even memorise 200 registered brains (they look alike); a single CSF-fraction number
# beat it. So: FastSurfer atlas of the study template -> per-region intensity stats for every registered series.

def region_features(x):
    mask = np.load(MODEL_DIR / "brain_mask.npy")
    box = tuple(slice(max(a.min() - 2, 0), a.max() + 3) for a in np.nonzero(mask))
    atlas = np.load(MODEL_DIR / "template_atlas.npy")[box].ravel()
    flat = x.reshape(len(x), -1)
    cols, names = [], []
    for lab in np.unique(atlas):
        if lab == 0 or (atlas == lab).sum() < 8:
            continue
        v = flat[:, atlas == lab].astype(np.float32)
        cols += [v.mean(1), (v < 0.25).mean(1), (v > 0.6).mean(1), v.std(1)]
        names += [f"r{lab}_{s}" for s in ("mean", "dark", "bright", "std")]
    b = flat[:, mask[box].ravel()].astype(np.float32)
    cols += [(b < 0.25).mean(1), b.mean(1)]; names += ["brain_dark", "brain_mean"]
    return np.stack(cols, 1), names


def fit_predict_feat(F, y, fam, tr, te):
    from sklearn.ensemble import HistGradientBoostingClassifier
    X = np.column_stack([F, fam])
    clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=20,
                                         l2_regularization=1.0, class_weight="balanced", random_state=0,
                                         categorical_features=[X.shape[1] - 1])
    clf.fit(X[tr], y[tr])
    return clf.predict_proba(X[te]), clf


# ---------------------------------------------------------------- pretrained 3D ResNet + tabular branch (v4)
# One network: MedicalNet ResNet-10 (Med3D, pretrained on 23 medical segmentation sets, models/pretrained/) on the
# registered brain + an MLP on age, sex and the region features. ADNI age/sex need the Tables zip; until it is
# present those rows carry a "missing" flag.
PRETRAINED = ROOT / "models" / "pretrained" / "resnet_10_23dataset.pth"


def demographics(meta):
    """(n, 3) float32: age (years, NaN if unknown), sex (1 = female), missing flag."""
    lut = {}
    for fn, key in [("oasis_demographics.csv", "MRI ID"), ("oasis1_demographics.csv", "ID")]:
        p = ROOT / "experiments" / fn
        if p.exists():
            lut.update({r[key]: r for r in csv.DictReader(open(p))})
    out = np.full((len(meta), 3), np.nan, np.float32)
    for i, m in enumerate(meta):
        r = lut.get(m["date"]) or lut.get(m["date"].replace("_MR2", "_MR1"))  # OASIS-1 rescans: MR1 row
        if r and r.get("Age"):
            out[i] = float(r["Age"]), float(r["M/F"] == "F"), 0
        else:
            out[i, 2] = 1
    return out


def tabular(x, meta, fam):
    F = region_features(x)[0]
    return np.column_stack([F, demographics(meta), np.eye(len(FAMILIES))[fam]]).astype(np.float32)


def make_resnet(n_tab):
    import torch
    import torch.nn as nn

    class Basic(nn.Module):
        def __init__(self, i, o, stride=1, dil=1):
            super().__init__()
            self.conv1 = nn.Conv3d(i, o, 3, stride, dil, dil, bias=False); self.bn1 = nn.BatchNorm3d(o)
            self.conv2 = nn.Conv3d(o, o, 3, 1, dil, dil, bias=False); self.bn2 = nn.BatchNorm3d(o)
            self.downsample = (nn.Sequential(nn.Conv3d(i, o, 1, stride, bias=False), nn.BatchNorm3d(o))
                               if stride != 1 or i != o else None)

        def forward(self, v):
            r = v if self.downsample is None else self.downsample(v)
            return torch.relu(self.bn2(self.conv2(torch.relu(self.bn1(self.conv1(v))))) + r)

    class Net(nn.Module):  # MedicalNet resnet10 layout (layer3/4 dilated, stride 8), so its weights load by name
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv3d(1, 64, 7, 2, 3, bias=False); self.bn1 = nn.BatchNorm3d(64)
            self.maxpool = nn.MaxPool3d(3, 2, 1)
            self.layer1 = nn.Sequential(Basic(64, 64)); self.layer2 = nn.Sequential(Basic(64, 128, 2))
            self.layer3 = nn.Sequential(Basic(128, 256, 1, 2)); self.layer4 = nn.Sequential(Basic(256, 512, 1, 4))
            self.tab = nn.Sequential(nn.Linear(n_tab, 64), nn.ReLU(), nn.Dropout(0.3))
            self.head = nn.Sequential(nn.Dropout(0.5), nn.Linear(512 + 64, 3))

        def forward(self, v, t):
            v = self.maxpool(torch.relu(self.bn1(self.conv1(v))))
            v = self.layer4(self.layer3(self.layer2(self.layer1(v)))).mean((2, 3, 4))
            return self.head(torch.cat([v, self.tab(t)], 1))

    net = Net()
    sd = torch.load(PRETRAINED, map_location="cpu", weights_only=True)["state_dict"]
    missing, _ = net.load_state_dict({k.removeprefix("module."): w for k, w in sd.items()}, strict=False)
    assert all(k.startswith(("tab.", "head.")) for k in missing), missing  # whole backbone must load
    return net


def fit_predict_resnet(x, T, y, tr, te, epochs, log=""):
    """Pretrained backbone at lr 1e-4, new layers at 1e-3. Tabular columns standardised on tr only."""
    import torch
    import torch.nn as nn
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0); rng = np.random.default_rng(0)
    mu, sd = np.nanmean(T[tr], 0), np.nanstd(T[tr], 0) + 1e-6
    Tz = np.nan_to_num((T - mu) / sd).astype(np.float32)
    model = make_resnet(T.shape[1]).to(dev)
    new = [p for n, p in model.named_parameters() if n.startswith(("tab.", "head."))]
    old = [p for n, p in model.named_parameters() if not n.startswith(("tab.", "head."))]
    opt = torch.optim.AdamW([{"params": old, "lr": 1e-4}, {"params": new, "lr": 1e-3}], weight_decay=1e-2)
    bs = 8
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [1e-4, 1e-3], total_steps=epochs * (len(tr) // bs + 1))
    w = torch.tensor(len(tr) / (3 * np.bincount(y[tr], minlength=3).clip(1)), dtype=torch.float32, device=dev)
    loss_fn = nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)
    scaler = torch.amp.GradScaler()

    def batches(ii, aug=False):
        for b in range(0, len(ii), bs):
            j = np.sort(ii[b:b + bs])
            v = torch.from_numpy(x[j].astype(np.float32)).unsqueeze(1).to(dev)
            nz = v > 0  # MedicalNet input convention: z-score over brain voxels
            m = (v * nz).sum((2, 3, 4), keepdim=True) / nz.sum((2, 3, 4), keepdim=True).clamp(min=1)
            s = (((v - m) * nz) ** 2).sum((2, 3, 4), keepdim=True) / nz.sum((2, 3, 4), keepdim=True).clamp(min=1)
            v = (v - m) / (s.sqrt() + 1e-6) * nz
            if aug:
                if rng.random() < 0.5:
                    v = v.flip(2)
                v = torch.roll(v, tuple(int(s) for s in rng.integers(-3, 4, 3)), (2, 3, 4))
                v = v * float(rng.uniform(0.9, 1.1))
            yield v, torch.from_numpy(Tz[j]).to(dev), torch.from_numpy(y[j]).to(dev), j

    for ep in range(epochs):
        model.train(); tot = 0
        for v, t, yy, _ in batches(rng.permutation(tr), aug=True):
            opt.zero_grad()
            with torch.autocast(dev.type, dtype=torch.float16):
                loss = loss_fn(model(v, t), yy)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * len(yy)
        print(f"  {log} epoch {ep + 1}/{epochs} train loss {tot / len(tr):.3f}", flush=True)
    model.eval(); out = {}
    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.float16):
        for v, t, _, j in batches(te):
            p = (model(v, t).float().softmax(1) + model(v.flip(2), t).float().softmax(1)) / 2  # flip TTA
            out.update(zip(j, p.cpu().numpy()))
    model.tab_norm = (mu, sd)
    return np.stack([out[i] for i in te]), model


def cv(epochs, tag, kind="cnn"):
    x, meta, use = load()
    y = np.array([int(m["label"]) for m in meta]); fam = np.array([FAMILIES.index(m["family"]) for m in meta])
    test, fold = split(meta, use)
    subj = np.array([m["subject"] for m in meta])
    devmask = use & np.array([s in fold for s in subj])
    fid = np.array([fold.get(s, -1) for s in subj])
    print(f"dev: {devmask.sum()} series / {len(fold)} patients; held-out test: {len(test)} patients (untouched)")
    F = region_features(x)[0] if kind == "feat" else None
    T = tabular(x, meta, fam) if kind == "resnet" else None
    idx, prob = [], []
    for k in range(FOLDS):
        tr, te = np.where(devmask & (fid != k))[0], np.where(devmask & (fid == k))[0]
        p = (fit_predict_feat(F, y, fam, tr, te) if kind == "feat"
             else fit_predict_resnet(x, T, y, tr, te, epochs, log=f"fold {k + 1}/{FOLDS}") if kind == "resnet"
             else fit_predict(x, y, fam, tr, te, epochs, log=f"fold {k + 1}/{FOLDS}"))[0]
        idx += list(te); prob += list(p)
    report(meta, idx, np.array(prob), f"cv_{tag}")


def test_run(epochs, tag, kind="cnn"):
    x, meta, use = load()
    y = np.array([int(m["label"]) for m in meta]); fam = np.array([FAMILIES.index(m["family"]) for m in meta])
    test, fold = split(meta, use)
    subj = np.array([m["subject"] for m in meta])
    tr = np.where(use & np.array([s in fold for s in subj]))[0]
    te = np.where(use & np.array([s in test for s in subj]))[0]
    unl = np.where(np.array([m["ok"] == "True" and int(m["label"]) < 0 for m in meta]))[0]
    if kind == "feat":
        import pickle
        F, names = region_features(x)
        p, clf = fit_predict_feat(F, y, fam, tr, np.concatenate([te, unl]))
        with open(EXP / f"model_{tag}.pkl", "wb") as f:
            pickle.dump({"model": clf, "features": names, "classes": CLASSES, "families": FAMILIES}, f)
        report(meta, te, p[:len(te)], f"test_{tag}")
        print("\nseries with no diagnosis on file (prediction only):\n" + "\n".join(
            f"   {meta[i]['subject']} {meta[i]['date']} {meta[i]['series']}: {CLASSES[int(q.argmax())]} {np.round(q, 2)}"
            for i, q in zip(unl, p[len(te):])))
        return
    import torch
    if kind == "resnet":
        p, model = fit_predict_resnet(x, tabular(x, meta, fam), y, tr, te, epochs, log="final")
        torch.save({"state": model.state_dict(), "tab_norm": model.tab_norm, "classes": CLASSES,
                    "families": FAMILIES, "size": SIZE}, EXP / f"model_{tag}.pt")
        report(meta, te, p, f"test_{tag}")
        return
    p, model = fit_predict(x, y, fam, tr, te, epochs, log="final")
    torch.save({"state": model.state_dict(), "classes": CLASSES, "families": FAMILIES, "size": SIZE},
               EXP / f"model_{tag}.pt")
    report(meta, te, p, f"test_{tag}")
    if len(unl):  # sessions with no diagnosis on file: predictions only
        import torch as T
        dev = next(model.parameters()).device
        with T.no_grad():
            pr = [model(T.from_numpy(x[[i]].astype(np.float32)).unsqueeze(1).to(dev),
                        T.tensor([fam[i]], device=dev)).softmax(1)[0].cpu().numpy() for i in unl]
        print("\nunlabelled series predictions:\n" + "\n".join(
            f"   {meta[i]['subject']} {meta[i]['date']} {meta[i]['series']}: {CLASSES[int(q.argmax())]} {np.round(q, 2)}"
            for i, q in zip(unl, pr)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "register", "prep_oasis", "cv", "test"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--model", choices=["cnn", "feat", "resnet"], default="feat")
    ap.add_argument("--release", choices=["1", "2"], default="2", help="OASIS release for prep_oasis")
    a = ap.parse_args()
    {"prep": prep, "register": register, "prep_oasis": lambda: prep_oasis(a.release), "cv": lambda: cv(a.epochs, a.tag, a.model),
     "test": lambda: test_run(a.epochs, a.tag, a.model)}[a.cmd]()
