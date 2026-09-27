"""Synthetic cohort, ICV adjustment, site harmonisation and missing-data rules (FR-06 to FR-08)."""

import numpy as np
import pandas as pd
import pytest

from ml.data.cohort import MODEL_FEATURES, SITES, generate_site_cohort
from ml.data.preprocessing import MissingDataError, REFERENCE_ICV, icv_adjust
from ml.federated.federation import SiteNode, fit_preprocessor


def test_cohort_is_reproducible_and_has_expected_labels():
    a = generate_site_cohort(SITES[2], seed=1)
    b = generate_site_cohort(SITES[2], seed=1)
    pd.testing.assert_frame_equal(a, b)
    mci = a[a["diagnosis"] == "MCI"]
    assert mci["converted_24m"].notna().all()
    assert a.loc[a["diagnosis"] != "MCI", "converted_24m"].isna().all()
    assert 0.2 < mci["converted_24m"].mean() < 0.45  # roughly one in three converts (PRD 4.2)


def test_icv_adjustment_rescales_to_reference_head():
    df = pd.DataFrame({"hippocampus": [7000.0], "entorhinal": [3500.0], "ventricles": [30000.0],
                       "whole_brain": [1_000_000.0], "icv": [1_750_000.0]})
    out = icv_adjust(df)
    assert out["hippocampus"].iloc[0] == pytest.approx(7000 * REFERENCE_ICV / 1_750_000)


def test_harmonisation_removes_site_offset(site_records):
    nodes = [SiteNode(s, df, "staging") for s, df in site_records.items()]
    pre = fit_preprocessor(nodes)

    def site_means(harmonise):
        means = {}
        for site_id, df in site_records.items():
            cn = df[df["diagnosis"] == "CN"]
            values = pre.harmonise(cn, site_id) if harmonise else icv_adjust(cn)
            means[site_id] = values["hippocampus"].mean()
        return np.ptp(list(means.values()))

    # Cognitively normal controls should look alike across scanners once harmonised.
    assert site_means(harmonise=True) < 0.5 * site_means(harmonise=False)


def test_missing_data_rules(site_records):
    pre = fit_preprocessor([SiteNode(s, df, "staging") for s, df in site_records.items()])
    record = site_records["hospital_a"].iloc[0][MODEL_FEATURES + ["icv"]].to_dict()
    record = {k: (None if pd.isna(v) else float(v)) for k, v in record.items()}
    record.update(mmse=27.0, age=70.0, sex=1.0, education_years=14.0)

    with pytest.raises(MissingDataError, match="Required"):
        pre.check_record({**record, "mmse": None})
    with pytest.raises(MissingDataError, match="missing"):
        pre.check_record({k: (v if k in ("age", "sex", "education_years", "mmse") else None) for k, v in record.items()})

    x, missing = pre.transform(pd.DataFrame([{**record, "csf_abeta42": None}]), "hospital_a")
    column = MODEL_FEATURES.index("csf_abeta42")
    assert x[0, column] == 0.0 and x[0, len(MODEL_FEATURES) + column] == 1.0
    assert missing[0, column]
