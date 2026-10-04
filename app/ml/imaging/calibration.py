"""Put FastSurfer volumes on the scale the model was trained on (imaging Option A, step 3).

The model learned from ADNI's UCSF FreeSurfer volumes, rescaled to the v6 release
(app/ml/data/adni.py). FastSurfer measures the same brains a little differently, and its
intracranial volume is a brain-mask stand-in. Scanning ADNI participants with both gives
pairs; one straight line per region maps FastSurfer to FreeSurfer v6:
    freesurfer_v6 = intercept + slope * fastsurfer
How well it works is reported as the leave-one-out error: each scan is predicted by a line
fitted without it.
"""

import os
import re
from datetime import datetime, timezone
from typing import Dict, List

import numpy as np
import pandas as pd

REGIONS = ["hippocampus", "entorhinal", "ventricles", "whole_brain", "icv"]
MATCH_WINDOW_DAYS = 30
MIN_PAIRS = 10


def rid_from_ptid(ptid: str) -> int:
    """ADNI participant ID '002_S_0413' -> roster ID 413."""
    return int(ptid.split("_")[-1])


def scan_date(folder_name: str) -> str:
    """ADNI download folder '2011-06-16_12_27_07.0' -> '2011-06-16'."""
    return re.match(r"\d{4}-\d{2}-\d{2}", folder_name).group(0)


def reference_volumes(freesurfer: pd.DataFrame, factors: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    """ADNI FreeSurfer rows rescaled to v6 with the cohort's per-release factors."""
    out = freesurfer.copy()
    for name in REGIONS:
        out[name] = out[name] * out["freesurfer"].map(factors[name])
    return out


def match(scans: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Pair each measured scan (ptid, date, <region>) with the closest FreeSurfer row of the same
    participant within MATCH_WINDOW_DAYS. Columns: <region>_fs (FastSurfer), <region>_ref (ADNI)."""
    ref = reference.dropna(subset=["EXAMDATE"]).assign(rid=lambda d: d["RID"].astype(int),
                                                      ref_date=lambda d: pd.to_datetime(d["EXAMDATE"]))
    rows = scans.assign(rid=scans["ptid"].map(rid_from_ptid), scan_date=pd.to_datetime(scans["date"]))
    pairs = rows.merge(ref, on="rid", suffixes=("_fs", "_ref"))
    pairs["gap_days"] = (pairs["ref_date"] - pairs["scan_date"]).dt.days.abs()
    pairs = pairs[pairs["gap_days"] <= MATCH_WINDOW_DAYS].sort_values("gap_days")
    return pairs.groupby(["ptid", "date"], as_index=False).first()


def _line(x: np.ndarray, y: np.ndarray):
    slope, intercept = np.polyfit(x, y, 1)
    return float(slope), float(intercept)


def fit(pairs: pd.DataFrame) -> dict:
    """One line per region, with leave-one-out error. Needs MIN_PAIRS complete pairs per region."""
    regions = {}
    for name in REGIONS:
        ok = pairs[[f"{name}_fs", f"{name}_ref"]].dropna()
        x, y = ok[f"{name}_fs"].to_numpy(float), ok[f"{name}_ref"].to_numpy(float)
        if len(x) < MIN_PAIRS:
            continue
        slope, intercept = _line(x, y)
        loo = []
        for i in range(len(x)):
            keep = np.arange(len(x)) != i
            s, b = _line(x[keep], y[keep])
            loo.append(abs(b + s * x[i] - y[i]) / y[i])
        raw_error = np.abs(x - y) / y
        regions[name] = {
            "slope": slope, "intercept": intercept, "n": int(len(x)),
            "r": float(np.corrcoef(x, y)[0, 1]),
            "error_before_pct": round(float(np.median(raw_error)) * 100, 1),
            "error_after_pct": round(float(np.median(loo)) * 100, 1),  # median, leave-one-out
        }
    return {"fitted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "reference": "FreeSurfer v6 (ADNI UCSF)",
            "match_window_days": MATCH_WINDOW_DAYS, "regions": regions}


def apply(volumes: Dict[str, float], calibration: dict) -> Dict[str, float]:
    """Calibrated volumes for the regions the calibration covers; the rest unchanged."""
    out = dict(volumes)
    for name, line in calibration.get("regions", {}).items():
        if out.get(name) is not None:
            out[name] = line["intercept"] + line["slope"] * out[name]
    return out


def find_t1_scans(mri_dir: str) -> List[dict]:
    """T1 image folders in an ADNI download: <PTID>/<series>/<date_time>/<I-number>/*.dcm.

    One per participant and date; an original acquisition is preferred over a repeat.
    """
    from ml.imaging.scans import classify

    found: Dict[tuple, dict] = {}
    for ptid in sorted(os.listdir(mri_dir)):
        if not re.match(r"^\d{3}_S_\d{4}$", ptid):
            continue
        for series in sorted(os.listdir(os.path.join(mri_dir, ptid))):
            if classify(series.replace("_", " ")) != "t1":
                continue
            for when in sorted(os.listdir(os.path.join(mri_dir, ptid, series))):
                for image in sorted(os.listdir(os.path.join(mri_dir, ptid, series, when))):
                    key = (ptid, scan_date(when))
                    repeat = "repeat" in series.lower()
                    if key in found and (repeat or not found[key]["repeat"]):
                        continue
                    found[key] = {"ptid": ptid, "date": key[1], "series": series, "repeat": repeat,
                                  "path": os.path.join(mri_dir, ptid, series, when, image)}
    return list(found.values())
