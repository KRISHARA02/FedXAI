"""FastSurfer -> FreeSurfer v6 calibration (imaging step A3) on synthetic pairs."""

import os

import numpy as np
import pandas as pd

from ml.imaging import calibration


def test_fit_recovers_the_line_and_reports_leave_one_out_error():
    rng = np.random.RandomState(0)
    fs = rng.uniform(5000, 9000, 40)
    pairs = pd.DataFrame({"hippocampus_fs": fs, "hippocampus_ref": 300 + 0.9 * fs + rng.normal(0, 50, 40)})
    for name in ("entorhinal", "ventricles", "whole_brain", "icv"):
        pairs[f"{name}_fs"] = pairs[f"{name}_ref"] = np.nan
    pairs.loc[:5, ["icv_fs", "icv_ref"]] = 1.0  # 6 pairs: too few to calibrate
    result = calibration.fit(pairs)
    line = result["regions"]["hippocampus"]
    assert abs(line["slope"] - 0.9) < 0.03 and line["n"] == 40 and line["r"] > 0.99
    assert line["error_after_pct"] < 1.5 < line["error_before_pct"]  # raw FastSurfer is ~5-10% off
    assert set(result["regions"]) == {"hippocampus"}
    assert calibration.apply({"hippocampus": 7000.0, "icv": 1.4e6}, result) == {
        "hippocampus": line["intercept"] + line["slope"] * 7000.0, "icv": 1.4e6}


def test_scans_are_matched_to_the_same_participant_within_30_days():
    scans = pd.DataFrame([{"ptid": "002_S_0413", "date": "2011-06-16", **{r: 1.0 for r in calibration.REGIONS}}])
    reference = pd.DataFrame([
        {"RID": 413, "EXAMDATE": "2011-09-01", "freesurfer": "5.1", **{r: 3.0 for r in calibration.REGIONS}},  # too far
        {"RID": 413, "EXAMDATE": "2011-06-20", "freesurfer": "5.1", **{r: 2.0 for r in calibration.REGIONS}},
        {"RID": 999, "EXAMDATE": "2011-06-16", "freesurfer": "5.1", **{r: 9.0 for r in calibration.REGIONS}},  # someone else
    ])
    pairs = calibration.match(scans, reference)
    assert len(pairs) == 1 and pairs.iloc[0]["hippocampus_ref"] == 2.0 and pairs.iloc[0]["gap_days"] == 4


def test_reference_volumes_use_the_cohort_release_factors():
    rows = pd.DataFrame({"freesurfer": ["5.1", "6.0"], **{r: [100.0, 100.0] for r in calibration.REGIONS}})
    factors = {r: {"5.1": 1.1, "6.0": 1.0} for r in calibration.REGIONS}
    assert np.allclose(calibration.reference_volumes(rows, factors)["hippocampus"], [110.0, 100.0])


def test_t1_scans_are_found_in_an_adni_download(tmp_path):
    for rel in ("002_S_0413/MP-RAGE/2006-11-15_09_30_01.0/I30117", "002_S_0413/MP-RAGE_REPEAT/2006-11-15_09_40_00.0/I30118",
                "002_S_0413/MPRAGE_REPEAT/2007-06-01_10_00_00.0/I55000", "002_S_0413/Axial_T2-FLAIR/2011-06-16_13_00_48.0/I1",
                "002_S_0413/3_Plane_Localizer/2011-06-16_12_00_00.0/I2", "notes/readme"):
        os.makedirs(tmp_path / rel)
    found = {(s["date"], s["series"]) for s in calibration.find_t1_scans(str(tmp_path))}
    assert found == {("2006-11-15", "MP-RAGE"), ("2007-06-01", "MPRAGE_REPEAT")}  # original preferred; repeat if alone
