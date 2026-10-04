"""Richer FreeSurfer 7 measures (app/ml/data/mri_regions.py)."""

import numpy as np
import pandas as pd
import pytest

from ml.data import mri_regions
from ml.data.cohort import FEATURE_BY_NAME, FEATURES, LEGACY_MODEL_FEATURES, MODEL_FEATURES, VOLUMETRIC_FEATURES


def _fs7_row(rid, date, release, thickness, amygdala_half, qc="Pass"):
    row = {"RID": rid, "VISCODE2": "bl", "EXAMDATE": date, "FSVER": release, "OVERALLQC": qc,
           "TEMPQC": "Pass", "VENTQC": "Pass", "ST10CV": 1.5e6, "ST12SV": amygdala_half, "ST71SV": amygdala_half}
    for left, right in mri_regions.REGION_THICKNESS.values():
        row[left] = row[right] = thickness
    return row


@pytest.fixture
def adni_dir(tmp_path):
    rows = []
    for i in range(8):  # cognitively normal participants, both releases, for the release factors
        release = "7.2.0" if i % 2 == 0 else "7.4.1"
        scale = 1.0 if release == "7.2.0" else 1.1  # 7.4.1 reads 10% thicker and larger
        rows.append(_fs7_row(i + 1, "2020-01-01", release, 2.8 * scale, 1400 * scale))
    rows.append(_fs7_row(20, "2020-01-01", "7.4.1", 2.75, 1320))   # MCI on 7.4.1: rescaled to 7.2.0
    rows.append(_fs7_row(21, "2020-01-01", "7.2.0", 2.5, 1200, qc="Fail"))  # rated failure: dropped
    rows.append(_fs7_row(22, "2020-01-01", "7.2.0", 9.0, 1200))   # implausible thickness: missing
    pd.DataFrame(rows).to_csv(tmp_path / "UCSFFSX7.csv", index=False)
    return str(tmp_path)


@pytest.fixture
def cohort():
    rids = list(range(1, 9)) + [20, 21, 22]
    return pd.DataFrame({"rid": rids, "baseline_date": pd.Timestamp("2020-01-10"),
                         "diagnosis": ["CN"] * 8 + ["MCI"] * 3, "age": 72.0, "sex": [0.0, 0.0, 1.0, 1.0] * 2 + [1.0] * 3})


def test_measures_are_matched_qc_checked_and_put_on_one_release(adni_dir, cohort):
    factors = mri_regions.add_mri_measures(cohort, adni_dir)
    rows = cohort.set_index("rid")
    assert factors["entorhinal_thickness"]["7.4.1"] == pytest.approx(1 / 1.1)
    assert rows.loc[20, "entorhinal_thickness"] == pytest.approx(2.75 / 1.1)
    assert rows.loc[20, "signature_thickness"] == pytest.approx(2.75 / 1.1)
    assert rows.loc[20, "amygdala"] == pytest.approx(2640 / 1.1)
    assert rows.loc[1, "amygdala"] == pytest.approx(2800)
    assert rows.loc[21, ["entorhinal_thickness", "amygdala"]].isna().all()  # failed QC
    assert np.isnan(rows.loc[22, "entorhinal_thickness"]) and rows.loc[22, "amygdala"] == pytest.approx(2400)
    assert "raw_icv" not in cohort and "fs7_release" not in cohort


def test_model_inputs_include_the_mri_measures():
    for name in list(mri_regions.REGION_THICKNESS) + ["amygdala"]:
        assert name in MODEL_FEATURES
    assert "amygdala" in VOLUMETRIC_FEATURES and "entorhinal_thickness" not in VOLUMETRIC_FEATURES
    assert "signature_thickness" not in MODEL_FEATURES  # experiment-only composite


def test_use_mri_features_marks_only_volumes_as_volumetric():
    saved = (list(FEATURES), list(MODEL_FEATURES), list(VOLUMETRIC_FEATURES), dict(FEATURE_BY_NAME))
    try:
        MODEL_FEATURES[:] = LEGACY_MODEL_FEATURES
        VOLUMETRIC_FEATURES[:] = [n for n in VOLUMETRIC_FEATURES if n != "amygdala"]
        mri_regions.use_mri_features(["entorhinal_thickness", "amygdala"])
        assert MODEL_FEATURES[-2:] == ["entorhinal_thickness", "amygdala"]
        assert "amygdala" in VOLUMETRIC_FEATURES and "entorhinal_thickness" not in VOLUMETRIC_FEATURES
    finally:
        FEATURES[:], MODEL_FEATURES[:], VOLUMETRIC_FEATURES[:] = saved[0], saved[1], saved[2]
        FEATURE_BY_NAME.clear()
        FEATURE_BY_NAME.update(saved[3])


def test_preprocessor_remembers_its_features_and_old_artefacts_load_with_the_original_inputs():
    from ml.data.preprocessing import FeaturePreprocessor
    stats = {n: 0.0 for n in MODEL_FEATURES}
    pre = FeaturePreprocessor({}, {}, {}, means=stats, stds={n: 1.0 for n in MODEL_FEATURES})
    data = pre.to_dict()
    assert data["features"] == MODEL_FEATURES
    assert FeaturePreprocessor.from_dict(data).features == MODEL_FEATURES

    del data["features"]  # saved before the feature list was stored
    old = FeaturePreprocessor.from_dict(data)
    assert old.features == LEGACY_MODEL_FEATURES and old.num_inputs == 2 * len(LEGACY_MODEL_FEATURES)
    record = {n: 1.0 for n in MODEL_FEATURES}
    x, _ = old.transform(pd.DataFrame([record]), "hospital_a")
    assert x.shape == (1, 2 * len(LEGACY_MODEL_FEATURES))
    assert old.input_columns("whole_brain") == [18, 37]
