"""Month-12 landmark cohort and change features (app/ml/data/longitudinal.py)."""

import numpy as np
import pandas as pd
import pytest

from ml.data import adni, longitudinal
from ml.data.cohort import FEATURE_BY_NAME, FEATURES, MODEL_FEATURES

BASE = pd.Timestamp("2015-01-01")


def _day(month: int) -> pd.Timestamp:
    return BASE + pd.Timedelta(days=round(month * 365.25 / 12))


# rid: follow-up visits (month, diagnosis) after an MCI baseline
FOLLOW_UP = {
    1: [(12, "MCI"), (24, "Dementia")],              # converts within 24 months of the landmark
    2: [(12, "MCI"), (24, "MCI"), (36, "MCI")],       # stable, seen at landmark + 24
    3: [(6, "Dementia"), (12, "Dementia")],           # demented before the landmark: excluded
    4: [(12, "MCI"), (24, "MCI")],                   # too little follow-up: no label
    5: [(24, "MCI"), (36, "MCI")],                   # no landmark visit: excluded
    6: [(12, "MCI"), (36, "MCI"), (48, "Dementia")],  # converts after the horizon: stable
}


@pytest.fixture
def adni_dir(tmp_path):
    rows = []
    for rid, visits in FOLLOW_UP.items():
        rows.append({"RID": rid, "VISCODE2": "bl", "EXAMDATE": BASE.date(), "DIAGNOSIS": "MCI"})
        rows += [{"RID": rid, "VISCODE2": f"m{m:02d}" if m < 10 else f"m{m}", "EXAMDATE": _day(m).date(), "DIAGNOSIS": d}
                 for m, d in visits]
    pd.DataFrame(rows).to_csv(tmp_path / "DXSUM.csv", index=False)
    return str(tmp_path)


@pytest.fixture
def baseline():
    rids = list(FOLLOW_UP)
    base = pd.DataFrame({
        "rid": rids, "ptid": [f"{100 + r}_S_{r:04d}" for r in rids], "phase": "ADNI2", "adni_site": [f"{100 + r}" for r in rids],
        "baseline_date": BASE, "diagnosis": "MCI", "age": 70.0, "sex": 1.0, "education_years": 16.0, "apoe4": 1.0,
        "csf_abeta42": 800.0, "csf_ptau181": 30.0, "csf_ttau": 300.0, "plasma_ptau217": np.nan,
        "mmse": 28.0, "moca": 24.0, "adas_cog13": 15.0, "cdr_sb": 1.0, "faq": 2.0, "ravlt_immediate": 35.0, "ravlt_forgetting": 5.0,
        "hippocampus": 7000.0, "entorhinal": 3500.0, "ventricles": 30000.0, "whole_brain": 1.0e6, "icv": 1.5e6,
        "freesurfer": "7.2.0",
    })
    base.attrs["freesurfer_factors"] = {n: {"7.2.0": 1.0, "6.0": 1.0} for n in longitudinal.VOLUMES}
    return base


@pytest.fixture
def stub_measurements(monkeypatch):
    """Landmark measurements; records the anchor dates the builder asks for."""
    asked = []

    def scores(adni_dir, anchors, codes=("sc", "bl")):
        asked.append((list(anchors["baseline_date"]), codes))
        return pd.DataFrame({"mmse": 25.0, "moca": 22.0, "adas_cog13": 18.0, "cdr_sb": 2.0, "faq": 4.0,
                             "ravlt_immediate": 30.0, "ravlt_forgetting": 6.0}, index=anchors.index)

    def volumes(adni_dir, anchors, codes=("sc", "bl")):
        asked.append((list(anchors["baseline_date"]), codes))
        release = ["6.0" if rid == 2 else "7.2.0" for rid in anchors["rid"]]  # rid 2 rescanned on another release
        return pd.DataFrame({"hippocampus": 6860.0, "entorhinal": 3400.0, "ventricles": 33000.0, "whole_brain": 0.99e6,
                             "icv": 1.5e6, "freesurfer": release}, index=anchors["rid"].to_numpy())

    monkeypatch.setattr(adni, "cognitive_scores", scores)
    monkeypatch.setattr(adni, "_freesurfer", volumes)
    return asked


def test_landmark_patients_and_labels(adni_dir, baseline):
    visits = longitudinal.landmark_visits(adni_dir, baseline).set_index("rid")
    assert sorted(visits.index) == [1, 2, 4, 6]  # 3 demented by month 12, 5 has no month-12 visit
    labels = visits["converted_24m"]
    assert labels[1] == 1 and labels[2] == 0 and labels[6] == 0 and np.isnan(labels[4])


def test_features_come_from_the_landmark_visit_only(adni_dir, baseline, stub_measurements):
    cohort = longitudinal.build_landmark_cohort(adni_dir, baseline).set_index("rid")
    for dates, codes in stub_measurements:
        assert codes == ("m12",)
        assert all(d == _day(12) for d in dates)  # never a visit after the prediction point
    years = (_day(12) - BASE).days / 365.25
    assert cohort.loc[1, "mmse"] == 25
    assert cohort.loc[1, "mmse_change"] == pytest.approx(-3 / years)
    assert cohort.loc[1, "adas_cog13_change"] == pytest.approx(3 / years)
    assert cohort.loc[1, "hippocampus_change"] == pytest.approx(-2.0 / years)
    assert cohort.loc[1, "ventricles_change"] == pytest.approx(10.0 / years)
    assert cohort.loc[1, "age"] == pytest.approx(71.0, abs=0.05)
    assert cohort.loc[1, "csf_abeta42"] == 800  # biomarkers carried from baseline
    assert (cohort["diagnosis"] == "MCI").all()


def test_volume_change_needs_the_same_freesurfer_release(adni_dir, baseline, stub_measurements):
    cohort = longitudinal.build_landmark_cohort(adni_dir, baseline).set_index("rid")
    assert np.isnan(cohort.loc[2, "hippocampus_change"]) and np.isnan(cohort.loc[2, "ventricles_change"])
    assert not np.isnan(cohort.loc[2, "mmse_change"])


def test_use_change_features_extends_the_model_inputs():
    saved = (list(FEATURES), list(MODEL_FEATURES), dict(FEATURE_BY_NAME))
    try:
        longitudinal.use_change_features(["mmse_change", "hippocampus_change"])
        assert MODEL_FEATURES[-2:] == ["mmse_change", "hippocampus_change"]
        assert FEATURE_BY_NAME["mmse_change"].unit == "points / year"
        longitudinal.use_change_features(["mmse_change"])  # idempotent
        assert MODEL_FEATURES.count("mmse_change") == 1
    finally:
        FEATURES[:], MODEL_FEATURES[:] = saved[0], saved[1]
        FEATURE_BY_NAME.clear()
        FEATURE_BY_NAME.update(saved[2])
