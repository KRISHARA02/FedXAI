"""Month-12 landmark cohort with change-over-time features (ADNI).

The baseline cohort (app/ml/data/adni.py) predicts from a participant's first visit, so it
has no history to measure change from. Here the prediction is made at a later visit:

  * Landmark visit: the DXSUM visit LANDMARK_MONTHS after baseline (VISCODE2 "m12").
  * Patients: MCI at baseline and not diagnosed with dementia at any visit up to the landmark.
  * Label (column converted_24m, so the federation uses it unchanged): 1 if any visit in the
    HORIZON_MONTHS after the landmark is diagnosed Dementia; 0 if none is and the participant
    is seen at landmark + HORIZON_MONTHS or later; empty otherwise.
  * Single-visit features: cognitive scores and FreeSurfer volumes at the landmark visit, age
    at the landmark. Demographics, APOE and fluid biomarkers are the baseline values (the
    most recent measurement available at the landmark in ADNI).
  * Change features (CHANGE_FEATURES): landmark value minus baseline value per year, for
    scores in points/year, for volumes in percent/year. A volume change needs both scans from
    the same FreeSurfer release, otherwise release differences would read as atrophy.
    Only visits up to the landmark are used: nothing after the prediction point.

Landmark volumes are put on the reference FreeSurfer scale with the factors estimated on the
baseline cohort (calibrate_freesurfer).
"""

from typing import Dict, List

import numpy as np
import pandas as pd

from ml.data import adni
from ml.data.cohort import FEATURE_BY_NAME, FEATURES, MODEL_FEATURES, Feature

LANDMARK_MONTHS = 12
HORIZON_MONTHS = 24

CHANGE_FEATURES: List[Feature] = [
    Feature("mmse_change", "MMSE change", "points / year", "Change over time", -15, 10),
    Feature("adas_cog13_change", "ADAS-Cog 13 change", "points / year", "Change over time", -20, 30),
    Feature("cdr_sb_change", "CDR-SB change", "points / year", "Change over time", -6, 10),
    Feature("faq_change", "FAQ change", "points / year", "Change over time", -15, 20),
    Feature("hippocampus_change", "Hippocampal volume change", "% / year", "Change over time", -25, 15),
    Feature("ventricles_change", "Ventricular volume change", "% / year", "Change over time", -20, 60),
]
SCORE_CHANGES = ["mmse", "adas_cog13", "cdr_sb", "faq"]
VOLUME_CHANGES = ["hippocampus", "ventricles"]
VOLUMES = ["hippocampus", "entorhinal", "ventricles", "whole_brain", "icv"]
CARRIED_FROM_BASELINE = ["sex", "education_years", "apoe4", "csf_abeta42", "csf_ptau181", "csf_ttau", "plasma_ptau217"]


def landmark_visits(adni_dir: str, baseline: pd.DataFrame, landmark: int = LANDMARK_MONTHS,
                    horizon: int = HORIZON_MONTHS) -> pd.DataFrame:
    """Baseline-MCI participants still free of dementia at the landmark visit, with its date and label."""
    dx = adni._read(adni_dir, "DXSUM").dropna(subset=["DIAGNOSIS"])
    dx = dx.assign(month=adni._visit_month(dx["VISCODE2"])).dropna(subset=["month"])
    mci = set(baseline.loc[baseline["diagnosis"] == "MCI", "rid"])
    rows = []
    for rid, visits in dx[dx["RID"].isin(mci)].groupby("RID"):
        at = visits[visits["month"] == landmark]
        if at.empty or pd.isna(at["EXAMDATE"].iloc[0]) or (visits.loc[visits["month"] <= landmark, "DIAGNOSIS"] == "Dementia").any():
            continue
        after = visits[(visits["month"] > landmark) & (visits["month"] <= landmark + horizon)]
        if (after["DIAGNOSIS"] == "Dementia").any():
            label = 1.0
        elif (visits["month"] >= landmark + horizon).any():
            label = 0.0
        else:
            label = np.nan
        rows.append({"rid": int(rid), "landmark_date": pd.to_datetime(at["EXAMDATE"].iloc[0]), "converted_24m": label})
    return pd.DataFrame(rows)


def _calibrate(volumes: pd.DataFrame, factors: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    """Apply the baseline cohort's per-release factors; releases without factors become missing."""
    out = volumes.copy()
    for name in VOLUMES:
        out[name] = out[name] * out["freesurfer"].map(factors[name])
    out.loc[out["icv"].isna(), VOLUMES] = np.nan
    return out


def build_landmark_cohort(adni_dir: str, baseline: pd.DataFrame = None, landmark: int = LANDMARK_MONTHS,
                          horizon: int = HORIZON_MONTHS) -> pd.DataFrame:
    """One row per eligible participant at the landmark visit, in the baseline-cohort layout plus CHANGE_FEATURES."""
    if baseline is None:
        baseline = adni.build_baseline_cohort(adni_dir)
    visits = landmark_visits(adni_dir, baseline, landmark, horizon)
    base = baseline.set_index("rid").loc[visits["rid"]].reset_index()
    code = f"m{landmark}"
    anchors = pd.DataFrame({"rid": visits["rid"].to_numpy(), "baseline_date": visits["landmark_date"].to_numpy()})

    out = base[["rid", "ptid", "phase", "adni_site"]].copy()
    out["diagnosis"] = "MCI"
    years = (visits["landmark_date"].to_numpy() - base["baseline_date"].to_numpy()) / np.timedelta64(1, "D") / 365.25
    out["age"] = (base["age"].to_numpy() + years).round(1)
    for name in CARRIED_FROM_BASELINE:
        out[name] = base[name].to_numpy()

    scores = adni.cognitive_scores(adni_dir, anchors, codes=(code,))
    for name in scores.columns:
        out[name] = scores[name].to_numpy()
    volumes = _calibrate(adni._freesurfer(adni_dir, anchors, codes=(code,)), baseline.attrs["freesurfer_factors"])
    for name in VOLUMES + ["freesurfer"]:
        out[name] = volumes[name].to_numpy()

    for name in SCORE_CHANGES:
        out[f"{name}_change"] = (out[name].to_numpy() - base[name].to_numpy()) / years
    for name in VOLUME_CHANGES:
        same_release = out["freesurfer"].to_numpy() == base["freesurfer"].to_numpy()
        change = 100 * (out[name].to_numpy() / base[name].to_numpy() - 1) / years
        out[f"{name}_change"] = np.where(same_release, change, np.nan)
    for feature in CHANGE_FEATURES:
        out[feature.name] = out[feature.name].clip(feature.low, feature.high)

    out["converted_24m"] = visits["converted_24m"].to_numpy()
    return out


def to_site_records(cohort: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Per-node record tables, like adni.to_site_records, keeping the change features."""
    cohort = cohort.assign(site_id=adni.assign_nodes(cohort), subject_id=cohort["ptid"])
    features = [f.name for f in FEATURES] + [f.name for f in CHANGE_FEATURES]
    columns = ["subject_id", "site_id", "diagnosis"] + [c for c in features if c in cohort] + [
        "converted_24m", "phase", "adni_site", "freesurfer"]
    return {node: rows[columns].reset_index(drop=True) for node, rows in cohort.groupby("site_id")}


FOLLOWUP_MONTHS = (12, 24, 36, 48, 60, 72)


def build_followup_cohort(adni_dir: str, baseline: pd.DataFrame, months=FOLLOWUP_MONTHS) -> pd.DataFrame:
    """Later visits as extra training rows for the unified network, in the baseline-cohort layout.

    One row per participant and follow-up visit (VISCODE2 m12, m24, ...) with a DXSUM diagnosis: the stage label
    is that visit's diagnosis, the measurements are that visit's (cognitive scores, FreeSurfer volumes and
    FreeSurfer 7 regions, put on the baseline cohort's reference scale), demographics, APOE and fluid markers are
    the baseline values, age is age at the visit. converted_12m / converted_24m are labelled from that visit
    onward for participants who are MCI at it, exactly as the baseline labels are from baseline.
    Only the same 27 inputs as the baseline model: nothing about the past visits is used.
    """
    from ml.data import mri_regions

    dx = adni._read(adni_dir, "DXSUM").dropna(subset=["DIAGNOSIS", "EXAMDATE"])
    dx = dx.assign(month=adni._visit_month(dx["VISCODE2"])).dropna(subset=["month"])
    dx = dx[dx["RID"].isin(set(baseline["rid"]))]
    scans = mri_regions._scans(adni_dir)
    region_names = [f.name for f in mri_regions.MRI_FEATURES]
    parts = []
    for month in months:
        at = dx[dx["month"] == month].drop_duplicates("RID")
        if at.empty:
            continue
        anchors = pd.DataFrame({"rid": at["RID"].astype(int).to_numpy(),
                                "baseline_date": pd.to_datetime(at["EXAMDATE"]).to_numpy()})
        base = baseline.set_index("rid").loc[anchors["rid"]].reset_index()
        out = base[["rid", "ptid", "phase", "adni_site"]].copy()
        out["diagnosis"] = at["DIAGNOSIS"].replace({"Dementia": "AD"}).to_numpy()
        years = (anchors["baseline_date"].to_numpy() - base["baseline_date"].to_numpy()) / np.timedelta64(1, "D") / 365.25
        out["age"] = (base["age"].to_numpy() + years).round(1)
        for name in CARRIED_FROM_BASELINE:
            out[name] = base[name].to_numpy()
        code = f"m{month}"
        scores = adni.cognitive_scores(adni_dir, anchors, codes=(code,))
        for name in scores.columns:
            out[name] = scores[name].to_numpy()
        volumes = _calibrate(adni._freesurfer(adni_dir, anchors, codes=(code,)), baseline.attrs["freesurfer_factors"])
        for name in VOLUMES + ["freesurfer"]:
            out[name] = volumes[name].to_numpy()
        regions = adni._nearest(anchors, scans, "EXAMDATE", region_names + ["release"], codes=(code,))
        factors = baseline.attrs.get("region_factors") or {}
        for name in region_names:
            scale = regions["release"].map(factors[name]).to_numpy() if name in factors else np.nan
            out[name] = regions[name].to_numpy() * scale
        out["visit_month"] = month

        # conversion from this visit, for participants who are MCI at it
        history = dx[dx["RID"].isin(set(anchors["rid"]))]
        for horizon in (12, 24):
            labels = {}
            for rid, visits in history.groupby("RID"):
                after = visits[(visits["month"] > month) & (visits["month"] <= month + horizon)]
                if (after["DIAGNOSIS"] == "Dementia").any():
                    labels[int(rid)] = 1.0
                elif (visits["month"] >= month + horizon).any():
                    labels[int(rid)] = 0.0
            label = out["rid"].map(labels).to_numpy(float)
            out[f"converted_{horizon}m"] = np.where(out["diagnosis"].to_numpy() == "MCI", label, np.nan)
        parts.append(out)
    return pd.concat(parts, ignore_index=True)


def use_change_features(names: List[str]) -> None:
    """Add change features to the model's inputs for this process (experiments only).

    MODEL_FEATURES is shared by the preprocessing, the egress allow-list and the federation,
    so it is extended in place.
    """
    for feature in CHANGE_FEATURES:
        if feature.name not in names:
            continue
        if feature.name not in FEATURE_BY_NAME:
            FEATURES.append(feature)
            FEATURE_BY_NAME[feature.name] = feature
        if feature.name not in MODEL_FEATURES:
            MODEL_FEATURES.append(feature.name)
