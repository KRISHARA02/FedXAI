"""Richer MRI measures from FreeSurfer 7 (UCSFFSX7) for the baseline ADNI cohort.

The model's original MRI inputs were four volumes. UCSFFSX7 has 326 regional measures per scan;
this module reads cortical thickness in the regions Alzheimer's disease thins first, and amygdala
volume, each the mean (thickness) or sum (volume) of the left and right hemisphere. The seven
regional thicknesses and amygdala volume are model inputs (app/ml/data/cohort.py FEATURES), added
to the ADNI cohort by build_baseline_cohort; the signature composite is for experiments only.

  signature_thickness  mean of entorhinal, fusiform, inferior and middle temporal thickness
                       (the "AD signature" region set of Jack et al.)
  *_thickness          one region each (REGION_THICKNESS)
  amygdala             ST12SV + ST71SV, a volume: ICV-adjusted and site-harmonised like the others

Scans pass the same checks as app/ml/data/adni.py (rated failures dropped, ICV in range) and are
matched to the baseline visit the same way. FreeSurfer 7.4.1 (ADNI4) is put on the 7.2.0
scale with one factor per measure estimated on cognitively normal participants
(log measure ~ age + sex + release; amygdala relative to ICV). Thickness is not head-size
dependent, so it is not ICV-adjusted.
"""

import os
from typing import Dict, List

import numpy as np
import pandas as pd

from ml.data import adni
from ml.data.cohort import FEATURE_BY_NAME, FEATURES, MODEL_FEATURES, VOLUMETRIC_FEATURES, Feature

REGION_THICKNESS = {
    "entorhinal_thickness": ("ST24TA", "ST83TA"),
    "parahippocampal_thickness": ("ST44TA", "ST103TA"),
    "fusiform_thickness": ("ST26TA", "ST85TA"),
    "inferior_temporal_thickness": ("ST32TA", "ST91TA"),
    "middle_temporal_thickness": ("ST40TA", "ST99TA"),
    "precuneus_thickness": ("ST52TA", "ST111TA"),
    "inferior_parietal_thickness": ("ST31TA", "ST90TA"),
}
SIGNATURE_REGIONS = ["entorhinal_thickness", "fusiform_thickness", "inferior_temporal_thickness", "middle_temporal_thickness"]

MRI_FEATURES: List[Feature] = [
    # Experiment-only composite; the model uses the separate regions.
    Feature("signature_thickness", "AD-signature cortical thickness", "mm", "MRI cortical thickness", 1.0, 4.5),
    *[FEATURE_BY_NAME[name] for name in REGION_THICKNESS],
    FEATURE_BY_NAME["amygdala"],
]
REFERENCE_RELEASE = "7.2.0"


def _scans(adni_dir: str) -> pd.DataFrame:
    fs = adni._read(adni_dir, "UCSFFSX7")
    ok = (fs["OVERALLQC"] == "Pass") | fs["OVERALLQC"].isna() | (
        (fs["OVERALLQC"] == "Partial") & (fs.get("TEMPQC") == "Pass") & (fs.get("VENTQC") == "Pass"))
    fs = fs[ok & fs["ST10CV"].between(adni.ICV.low, adni.ICV.high)]
    out = pd.DataFrame({"RID": fs["RID"], "VISCODE2": fs.get("VISCODE2"), "EXAMDATE": fs["EXAMDATE"],
                        "release": fs["FSVER"].astype(str), "raw_icv": fs["ST10CV"],
                        "amygdala": fs["ST12SV"] + fs["ST71SV"]})
    for name, (left, right) in REGION_THICKNESS.items():
        out[name] = (fs[left] + fs[right]) / 2
    out["signature_thickness"] = out[SIGNATURE_REGIONS].mean(axis=1, skipna=False)
    for feature in MRI_FEATURES:  # failed segmentations give implausible values
        out.loc[~out[feature.name].between(feature.low, feature.high), feature.name] = np.nan
    return out


def add_mri_measures(cohort: pd.DataFrame, adni_dir: str) -> Dict[str, Dict[str, float]]:
    """Add MRI_FEATURES to the baseline cohort in place; returns the release factors.

    Without a UCSFFSX7 table with the regional columns, the measures are left missing.
    """
    names = [f.name for f in MRI_FEATURES]
    needed = ["ST12SV", "ST71SV", "FSVER"] + [c for pair in REGION_THICKNESS.values() for c in pair]
    path = os.path.join(adni_dir, "UCSFFSX7.csv")
    if not os.path.exists(path) or any(c not in pd.read_csv(path, nrows=0).columns for c in needed):
        for name in names:
            cohort[name] = np.nan
        return {}
    picked = adni._nearest(cohort[["rid", "baseline_date"]], _scans(adni_dir), "EXAMDATE",
                           names + ["release", "raw_icv"])
    for column in picked.columns:
        cohort[column if column != "release" else "fs7_release"] = picked[column].to_numpy()

    cn = (cohort["diagnosis"] == "CN").to_numpy()
    releases = sorted(cohort["fs7_release"].dropna().unique())
    others = [r for r in releases if r != REFERENCE_RELEASE]
    factors: Dict[str, Dict[str, float]] = {}
    for name in names:
        y = cohort[name] / cohort["raw_icv"] if name == "amygdala" else cohort[name]
        rows = cohort[cn & y.notna().to_numpy()]
        X = np.column_stack([np.ones(len(rows)), rows["age"] - 73, rows["sex"]]
                            + [(rows["fs7_release"] == r).astype(float) for r in others])
        coef = np.linalg.lstsq(X, np.log(y[rows.index]), rcond=None)[0]
        found = {r: float(np.exp(-c)) for r, c in zip(others, coef[3:])}
        found[REFERENCE_RELEASE] = 1.0
        cohort[name] = cohort[name] * cohort["fs7_release"].map(found)
        factors[name] = found
    cohort.drop(columns=["raw_icv", "fs7_release"], inplace=True)
    return factors


def use_mri_features(names: List[str]) -> None:
    """Add MRI features to the model's inputs for this process (experiments only).

    MODEL_FEATURES and VOLUMETRIC_FEATURES are shared by the preprocessing, the egress
    allow-list and the federation, so they are extended in place.
    """
    for feature in MRI_FEATURES:
        if feature.name not in names:
            continue
        if feature.name not in FEATURE_BY_NAME:
            FEATURES.append(feature)
            FEATURE_BY_NAME[feature.name] = feature
        if feature.name not in MODEL_FEATURES:
            MODEL_FEATURES.append(feature.name)
        if feature.volumetric and feature.name not in VOLUMETRIC_FEATURES:
            VOLUMETRIC_FEATURES.append(feature.name)
