"""Real-ADNI cohort builder (app/ml/data/adni.py) on a small hand-made set of ADNI-shaped tables."""

import numpy as np
import pandas as pd
import pytest

from ml.data.adni import assign_nodes, build_baseline_cohort, to_site_records

FS_COLUMNS = ["ST10CV", "ST29SV", "ST88SV", "ST24CV", "ST83CV", "ST30SV", "ST37SV", "ST89SV", "ST96SV",
              "ST17SV", "ST76SV", "ST18SV", "ST77SV", "ST1SV", "ST19SV", "ST78SV", "ST20SV", "ST79SV", "ST155SV"]

# rid: (site, phase, baseline diagnosis, follow-up visits as (month, diagnosis))
PARTICIPANTS = {
    1: ("011", "ADNI1", "MCI", [(12, "Dementia")]),                     # converter
    2: ("011", "ADNI1", "MCI", [(12, "MCI"), (24, "MCI")]),             # stable
    3: ("022", "ADNI2", "MCI", [(12, "MCI")]),                          # follow-up too short
    4: ("022", "ADNI2", "MCI", [(12, "MCI"), (24, "MCI"), (36, "Dementia")]),  # converts after 24 m: stable
    5: ("033", "ADNI3", "Dementia", []),
}
for rid in range(6, 18):  # cognitively normal participants for the FreeSurfer calibration
    PARTICIPANTS[rid] = (["011", "022", "033"][rid % 3], ["ADNI1", "ADNI2", "ADNI3"][rid % 3], "CN", [])

FS_TABLE = {"ADNI1": "UCSFFSX", "ADNI2": "UCSFFSX51", "ADNI3": "UCSFFSX6"}


def _date(month: int, days: int = 0) -> str:
    return (pd.Timestamp("2010-01-01") + pd.DateOffset(months=month) + pd.Timedelta(days=days)).strftime("%Y-%m-%d")


@pytest.fixture(scope="module")
def adni_dir(tmp_path_factory):
    folder = tmp_path_factory.mktemp("adni")
    rng = np.random.RandomState(0)
    dx, reg, demog, apoe, csf = [], [], [], [], []
    scores = {t: [] for t in ["MMSE", "MOCA", "ADAS", "CDR", "FAQ", "NEUROBAT"]}
    fs = {t: [] for t in FS_TABLE.values()}
    for rid, (site, phase, diagnosis, follow_up) in PARTICIPANTS.items():
        ptid = f"{site}_S_{rid:04d}"
        common = {"RID": rid, "PTID": ptid, "ORIGPROT": phase}
        dx.append({**common, "VISCODE2": "bl", "EXAMDATE": _date(0), "DIAGNOSIS": diagnosis})
        dx += [{**common, "VISCODE2": f"m{m:02d}", "EXAMDATE": _date(m), "DIAGNOSIS": d} for m, d in follow_up]
        reg.append({**common, "VISCODE2": "bl", "EXAMDATE": _date(0)})
        demog.append({"RID": rid, "VISDATE": _date(0), "PTDOB": "06/1940", "PTGENDER": ["Male", "Female"][rid % 2],
                      "PTEDUCAT": 16})
        apoe.append({"RID": rid, "GENOTYPE": "3/4" if rid % 2 else "3/3"})
        # MMSE at screening, 120 days before baseline: inside the screening window only.
        scores["MMSE"].append({"RID": rid, "VISCODE2": "sc", "VISDATE": _date(0, -120), "MMSCORE": 27})
        scores["MOCA"].append({"RID": rid, "VISCODE2": "m48", "VISDATE": _date(48), "MOCA": 20})  # too late
        scores["ADAS"].append({"RID": rid, "VISCODE2": "bl", "VISDATE": _date(0), "TOTAL13": 15.0})
        scores["CDR"].append({"RID": rid, "VISCODE2": "bl", "VISDATE": _date(0), "CDRSB": 1.5})
        scores["FAQ"].append({"RID": rid, "VISCODE2": "bl", "VISDATE": _date(0), "FAQTOTAL": -1})  # "not done"
        scores["NEUROBAT"].append({"RID": rid, "VISCODE2": "bl", "VISDATE": _date(0), "AVTOT1": 5, "AVTOT2": 7,
                                   "AVTOT3": 8, "AVTOT4": 9, "AVTOT5": 10, "AVDEL30MIN": 6})
        csf.append({"RID": rid, "VISCODE2": "bl", "EXAMDATE": _date(0), "ABETA42": 2500.0, "TAU": 300.0, "PTAU": 25.0})
        row = {"RID": rid, "EXAMDATE": _date(0, 10), "OVERALLQC": "Pass", "TEMPQC": "Pass", "VENTQC": "Pass"}
        row.update({c: 1000.0 + rng.rand() * 100 for c in FS_COLUMNS})
        row.update({"ST10CV": 1_500_000.0 * (0.9 if phase == "ADNI1" else 1.0), "ST155SV": 900_000.0,
                    "ST19SV": 230_000.0, "ST78SV": 230_000.0, "ST20SV": 220_000.0, "ST79SV": 220_000.0})
        if rid == 5:
            row["ST10CV"] = 5_000_000.0  # failed segmentation
        fs[FS_TABLE[phase]].append(row)

    tables = {"DXSUM": dx, "REGISTRY": reg, "PTDEMOG": demog, "APOERES": apoe, "UPENNBIOMK_ROCHE_ELECSYS": csf,
              **scores, **fs}
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(folder / f"{name}.csv", index=False)
    return str(folder)


@pytest.fixture(scope="module")
def cohort(adni_dir):
    import ml.data.adni as adni
    saved, adni.MIN_CALIBRATION_SCANS = adni.MIN_CALIBRATION_SCANS, 3  # the fixture has 4 CN scans per release
    try:
        return build_baseline_cohort(adni_dir).set_index("rid")
    finally:
        adni.MIN_CALIBRATION_SCANS = saved


def test_conversion_labels_use_the_24_month_window(cohort):
    assert cohort.loc[1, "converted_24m"] == 1
    assert cohort.loc[2, "converted_24m"] == 0
    assert np.isnan(cohort.loc[3, "converted_24m"])
    assert cohort.loc[4, "converted_24m"] == 0
    assert np.isnan(cohort.loc[5, "converted_24m"])  # not MCI
    assert cohort.loc[5, "diagnosis"] == "AD"


def test_measurements_are_matched_to_the_baseline_visit(cohort):
    assert (cohort["mmse"] == 27).all()           # screening record 120 days earlier
    assert cohort["moca"].isna().all()            # 48 months later is not baseline
    assert cohort["faq"].isna().all()             # ADNI "-1" means not done
    assert (cohort["ravlt_immediate"] == 39).all() and (cohort["ravlt_forgetting"] == 4).all()
    assert cohort.loc[1, "apoe4"] == 1 and cohort.loc[2, "apoe4"] == 0
    assert (cohort["csf_abeta42"] == 1700).all()  # clipped to the Elecsys measuring range
    assert cohort["plasma_ptau217"].isna().all()


def test_failed_segmentation_is_dropped_and_releases_are_calibrated(cohort):
    assert np.isnan(cohort.loc[5, "icv"])
    factors = cohort.attrs["freesurfer_factors"]
    assert factors["icv"]["6.0"] == 1.0
    # v4.3 ICVs were generated 10% smaller, so calibration scales them up to the v6 level.
    assert factors["icv"]["4.3"] == pytest.approx(1 / 0.9, rel=1e-6)
    adni1 = cohort[cohort["phase"] == "ADNI1"]["icv"]
    assert adni1.dropna().round().eq(1_500_000).all()


def test_nodes_keep_adni_sites_whole():
    cohort = pd.DataFrame({"adni_site": ["a"] * 50 + ["b"] * 30 + ["c"] * 15 + ["d"] * 5})
    nodes = assign_nodes(cohort)
    assert cohort.assign(node=nodes).groupby("adni_site")["node"].nunique().eq(1).all()
    # Targets 50 / 33.3 / 16.7: site d (5) goes to hospital_b, which is furthest below its share.
    assert nodes.value_counts().to_dict() == {"hospital_a": 50, "hospital_b": 35, "hospital_c": 15}


def test_site_records_have_the_synthetic_layout(cohort):
    from ml.data.cohort import MODEL_FEATURES
    sites = to_site_records(cohort.reset_index())
    for node, records in sites.items():
        assert {"subject_id", "site_id", "diagnosis", "converted_24m", "icv", *MODEL_FEATURES} <= set(records.columns)
        assert (records["site_id"] == node).all()


def test_moca_scored_from_items():
    from ml.data.adni import MOCA_ONE_POINT_ITEMS, moca_from_items
    perfect = {c: "Correct" for c in MOCA_ONE_POINT_ITEMS + [f"SERIAL{i}" for i in range(1, 6)]}
    perfect.update({f"DELW{i}": "Correct with No Cue" for i in range(1, 6)}, LETTERS=0, FFLUENCY=14)
    weaker = dict(perfect, CUBE="Incorrect", SERIAL2="Incorrect", SERIAL4="Incorrect", LETTERS=2, FFLUENCY=9,
                  DELW1="Correct with Category Cue", DELW3="Incorrect")
    missing_item = {k: v for k, v in perfect.items() if k != "CITY"}
    missing_item["CITY"] = None
    scores = moca_from_items(pd.DataFrame([perfect, weaker, missing_item]))
    # weaker: cube -1, serial 7s 3 correct -> 2 points (-1), letters -1, fluency -1, delayed recall 3/5 (-2)
    assert scores.iloc[0] == 30 and scores.iloc[1] == 24 and np.isnan(scores.iloc[2])
