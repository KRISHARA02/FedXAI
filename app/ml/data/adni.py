"""Real ADNI baseline cohort from the ADNIMERGE2 tables (PRD section 4.4, "ADNI - Validation").

Input: the CSV tables exported by scripts/extract_adnimerge.py into one folder.
Output: one baseline row per participant in the same layout as the synthetic site
records (app/ml/data/cohort.py), so the federation, the API and the interface use it unchanged.

Definitions
  * Baseline: the participant's DXSUM "bl" visit. Every measurement is taken from the
    record of that table closest in date to the baseline visit, within MATCH_WINDOW_DAYS,
    or within SCREENING_WINDOW_DAYS for records coded as the screening or baseline visit.
  * Diagnosis: DXSUM DIAGNOSIS at baseline; "Dementia" is reported as AD.
  * converted_24m (baseline MCI only): 1 if any visit up to month 24 is diagnosed
    Dementia; 0 if no such visit and the participant has a diagnosis at month 24 or
    later; left empty (excluded from the progression task) when follow-up is shorter.
  * Site: the ADNI site number (first three characters of PTID). Whole ADNI sites are
    grouped into the three federation nodes, so a site never spans two nodes.

Feature sources
  age               baseline date - date of birth (PTDEMOG PTDOB, month/year)
  sex, education    PTDEMOG PTGENDER, PTEDUCAT
  mmse              MMSE MMSCORE
  moca              MOCA MOCA; where the total is empty (ADNIGO, ADNI2) it is scored from the
                    items (moca_from_items), which reproduces every ADNI3/4 total exactly
  adas_cog13        ADAS TOTAL13
  cdr_sb            CDR CDRSB
  faq               FAQ FAQTOTAL
  ravlt_immediate   NEUROBAT AVTOT1 + ... + AVTOT5
  ravlt_forgetting  NEUROBAT AVTOT5 - AVDEL30MIN
  apoe4             APOERES GENOTYPE, number of e4 alleles
  csf_*             UPENNBIOMK_ROCHE_ELECSYS (Elecsys) ABETA42, PTAU, TAU, clipped to the
                    assay's measuring range as the table's COMMENT column reports
  plasma_ptau217    UPENN_PLASMA_FUJIREBIO_QUANTERIX pT217_F (Fujirebio Lumipulse, pg/mL), if extracted
  volumes, icv      UCSF FreeSurfer: UCSFFSX (v4.3, ADNI1), UCSFFSX51 (v5.1, ADNIGO/2),
                    UCSFFSX6 (v6, ADNI3); scans whose overall QC is Pass, or Partial with
                    the temporal and ventricular regions passing, and an ICV inside the
                    feature range (outside it the segmentation has failed)
                    hippocampus = ST29SV + ST88SV, entorhinal = ST24CV + ST83CV,
                    ventricles = ST30SV + ST37SV + ST89SV + ST96SV (lateral + inferior lateral),
                    whole_brain = cerebrum + cerebellum + brainstem (see _whole_brain), icv = ST10CV
  amygdala, *_thickness  UCSFFSX7 only: amygdala volume and the mean left/right cortical thickness
                    of seven regions (ml/data/mri_regions.py); missing when the scan has no
                    FreeSurfer 7 run

FreeSurfer calibration
  Volumes come from UCSFFSX7 (FreeSurfer 7.2.0 for ADNI1-3, 7.4.1 for ADNI4) when it has
  the baseline scan, otherwise from the older per-phase tables (4.3, 5.1, 6.0). Releases
  measure the same brain differently (v4.3 hippocampi of cognitively normal participants are
  about 0.4 SD smaller than v5.1/v6), so before the cohort is split into nodes each release
  is put on the 7.2.0 scale (6.0 when FreeSurfer 7 is absent) with one multiplicative factor
  per measure, estimated on the cognitively normal participants only:
      log(icv)             ~ age + sex + release
      log(volume / icv)    ~ age + sex + release      (icv already calibrated)
  This is data curation done once, before the federation, not part of the federated
  protocol; the per-node harmonisation (app/ml/data/preprocessing.py) then runs as usual.
  Most FreeSurfer 7 runs have no QC rating yet: unrated runs are kept, rated failures are
  dropped, and every scan must have an ICV and regional volumes inside the feature ranges.
"""

import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ml.data.cohort import FEATURE_BY_NAME, FEATURES, SITES

MATCH_WINDOW_DAYS = 90
SCREENING_WINDOW_DAYS = 365
FOLLOW_UP_MONTHS = 24
NODE_SHARES = (0.5, 1 / 3, 1 / 6)  # hospital_a, hospital_b, hospital_c

ELECSYS_RANGE = {"csf_abeta42": (200, 1700), "csf_ttau": (80, 1300), "csf_ptau181": (8, 120)}
FREESURFER_TABLES = {"UCSFFSX": "4.3", "UCSFFSX51": "5.1", "UCSFFSX6": "6.0", "UCSFFSX7": "7"}
# UCSFFSX7 reprocesses scans of every phase with FreeSurfer 7; when it has the same scan, it wins.
FREESURFER_PRIORITY = {"UCSFFSX7": 0, "UCSFFSX6": 1, "UCSFFSX51": 1, "UCSFFSX": 1}
_FEATURE_COLUMNS = [f.name for f in FEATURES]
MIN_CALIBRATION_SCANS = 30  # cognitively normal scans a release needs for its factors to be kept
ICV = FEATURE_BY_NAME["icv"]


def _read(adni_dir: str, table: str) -> pd.DataFrame:
    return pd.read_csv(os.path.join(adni_dir, f"{table}.csv"), low_memory=False)


def _visit_month(viscode: pd.Series) -> pd.Series:
    code = viscode.astype(str)
    months = pd.to_numeric(code.str.extract(r"^m(\d+)$")[0], errors="coerce")
    return months.where(code != "bl", 0.0)


def baseline_visits(adni_dir: str) -> pd.DataFrame:
    """One row per participant: RID, PTID, phase, site, baseline date and diagnosis."""
    dx = _read(adni_dir, "DXSUM")
    base = dx[dx["VISCODE2"] == "bl"].copy()
    registry = _read(adni_dir, "REGISTRY")
    reg_dates = registry[registry["VISCODE2"] == "bl"].groupby("RID")["EXAMDATE"].first()
    base["EXAMDATE"] = base["EXAMDATE"].fillna(base["RID"].map(reg_dates))
    base = base.dropna(subset=["EXAMDATE", "DIAGNOSIS"])
    return pd.DataFrame({
        "rid": base["RID"].astype(int).to_numpy(),
        "ptid": base["PTID"].to_numpy(),
        "phase": base["ORIGPROT"].to_numpy(),
        "adni_site": base["PTID"].str[:3].to_numpy(),
        "baseline_date": pd.to_datetime(base["EXAMDATE"]).to_numpy(),
        "diagnosis": base["DIAGNOSIS"].replace({"Dementia": "AD"}).to_numpy(),
    })


def conversion_labels(adni_dir: str, base: pd.DataFrame, months: int = FOLLOW_UP_MONTHS,
                      stages=("MCI",)) -> pd.Series:
    """`months`-month conversion-to-dementia label per RID for baseline `stages`
    (NaN for other stages or when follow-up is too short)."""
    dx = _read(adni_dir, "DXSUM").dropna(subset=["DIAGNOSIS"])
    dx = dx.assign(month=_visit_month(dx["VISCODE2"])).dropna(subset=["month"])
    eligible = set(base.loc[base["diagnosis"].isin(stages), "rid"])
    labels = {}
    for rid, visits in dx[dx["RID"].isin(eligible)].groupby("RID"):
        window = visits[visits["month"] <= months]
        if (window["DIAGNOSIS"] == "Dementia").any():
            labels[int(rid)] = 1.0
        elif (visits["month"] >= months).any():
            labels[int(rid)] = 0.0
    return base["rid"].map(labels)


def _nearest(base: pd.DataFrame, table: pd.DataFrame, date_col: str, columns: List[str],
             codes=("sc", "bl")) -> pd.DataFrame:
    """For each participant, the table row closest to the anchor date (``baseline_date``) within
    the window, or within the wider window for rows coded as the anchor visit itself (``codes``)."""
    rows = table.dropna(subset=[date_col]).copy()
    rows["RID"] = rows["RID"].astype(int)
    rows = rows.merge(base[["rid", "baseline_date"]], left_on="RID", right_on="rid")
    rows["gap"] = (pd.to_datetime(rows[date_col]) - rows["baseline_date"]).dt.days.abs()
    # Screening tests (MMSE, CDR) often precede the baseline visit by more than the window.
    screening = rows["VISCODE2"].isin(list(codes)) if "VISCODE2" in rows else False
    keep = (rows["gap"] <= MATCH_WINDOW_DAYS) | (screening & (rows["gap"] <= SCREENING_WINDOW_DAYS))
    rows = rows[keep].sort_values(["rid", "gap"] + (["priority"] if "priority" in rows else []))
    picked = rows.groupby("rid").first()[columns]
    return picked.reindex(base["rid"])


def _whole_brain(fs: pd.DataFrame, version: str) -> pd.Series:
    """Cerebrum + cerebellum (cortex and white matter) + brainstem.

    v4.3 reports cerebral cortex and white matter (ST19/ST78, ST20/ST79); v5.1 and v6
    report the supratentorial total (ST155SV). Each version's own definition is used.
    """
    cerebellum_brainstem = fs[["ST17SV", "ST76SV", "ST18SV", "ST77SV", "ST1SV"]].sum(axis=1, min_count=5)
    if version == "4.3":
        cerebrum = fs[["ST19SV", "ST78SV", "ST20SV", "ST79SV"]].sum(axis=1, min_count=4)
    else:
        cerebrum = fs["ST155SV"]
    return cerebrum + cerebellum_brainstem


def freesurfer_rows(adni_dir: str) -> pd.DataFrame:
    """Every quality-controlled FreeSurfer scan in the UCSF tables, with the cohort's volume definitions."""
    frames = []
    for table, version in FREESURFER_TABLES.items():
        if not os.path.exists(os.path.join(adni_dir, f"{table}.csv")):
            continue
        fs = _read(adni_dir, table)
        regional_ok = (fs.get("TEMPQC") == "Pass") & (fs.get("VENTQC") == "Pass")
        rated_ok = (fs["OVERALLQC"] == "Pass") | ((fs["OVERALLQC"] == "Partial") & regional_ok)
        if table == "UCSFFSX7":
            # Most FreeSurfer 7 runs have no QC rating yet: keep unrated runs, drop rated failures;
            # the plausibility checks below catch gross segmentation failures.
            rated_ok = rated_ok | fs["OVERALLQC"].isna()
            version = fs["FSVER"].astype(str)
        fs = fs[rated_ok & fs["ST10CV"].between(ICV.low, ICV.high)]  # implausible ICV: failed segmentation
        if isinstance(version, pd.Series):
            version = version[fs.index]
        frames.append(pd.DataFrame({
            "RID": fs["RID"],
            "EXAMDATE": fs["EXAMDATE"],
            "hippocampus": fs["ST29SV"] + fs["ST88SV"],
            "entorhinal": fs["ST24CV"] + fs["ST83CV"],
            "ventricles": fs[["ST30SV", "ST37SV", "ST89SV", "ST96SV"]].sum(axis=1, min_count=4),
            "whole_brain": _whole_brain(fs, FREESURFER_TABLES[table]),
            "icv": fs["ST10CV"],
            "freesurfer": version,
            "priority": FREESURFER_PRIORITY[table],
        }))
    scans = pd.concat(frames, ignore_index=True)
    plausible = np.ones(len(scans), dtype=bool)
    for name in ("hippocampus", "entorhinal", "ventricles", "whole_brain"):
        plausible &= scans[name].between(FEATURE_BY_NAME[name].low, FEATURE_BY_NAME[name].high).to_numpy()
    return scans[plausible].reset_index(drop=True)


def _freesurfer(adni_dir: str, base: pd.DataFrame, codes=("sc", "bl")) -> pd.DataFrame:
    volumes = ["hippocampus", "entorhinal", "ventricles", "whole_brain", "icv", "freesurfer"]
    return _nearest(base, freesurfer_rows(adni_dir), "EXAMDATE", volumes, codes)


def calibrate_freesurfer(cohort: pd.DataFrame, reference: Optional[str] = None) -> Dict[str, Dict[str, float]]:
    """Rescale volumes in place to the reference FreeSurfer release; returns the factors.

    The reference is FreeSurfer 7.2.0 when present (UCSFFSX7), otherwise 6.0. A release with
    fewer than MIN_CALIBRATION_SCANS cognitively normal scans cannot be calibrated reliably:
    its volumes are set to missing.
    """
    factors: Dict[str, Dict[str, float]] = {}
    volume_columns = ["hippocampus", "entorhinal", "ventricles", "whole_brain", "icv"]
    cn_scans = cohort[cohort["diagnosis"] == "CN"]["freesurfer"].value_counts()
    too_few = [r for r in cohort["freesurfer"].dropna().unique() if cn_scans.get(r, 0) < MIN_CALIBRATION_SCANS]
    dropped = cohort["freesurfer"].isin(too_few)
    cohort.loc[dropped, volume_columns] = np.nan
    cohort.loc[dropped, "freesurfer"] = np.nan
    releases = sorted(cohort["freesurfer"].dropna().unique())
    if reference is None:
        reference = "7.2.0" if "7.2.0" in releases else "6.0"
    others = [r for r in releases if r != reference]

    def fit(name: str, y: pd.Series) -> Dict[str, float]:
        rows = cohort[(cohort["diagnosis"] == "CN") & y.notna()]
        X = np.column_stack([np.ones(len(rows)), rows["age"] - 73, rows["sex"]]
                            + [(rows["freesurfer"] == r).astype(float) for r in others])
        coef = np.linalg.lstsq(X, np.log(y[rows.index]), rcond=None)[0]
        found = {r: float(np.exp(-c)) for r, c in zip(others, coef[3:])}
        found[reference] = 1.0
        factors[name] = found
        return found

    icv_factor = fit("icv", cohort["icv"])
    cohort["icv"] = cohort["icv"] * cohort["freesurfer"].map(icv_factor)
    for name in ("hippocampus", "entorhinal", "ventricles", "whole_brain"):
        factor = fit(name, cohort[name] / cohort["icv"])
        cohort[name] = cohort[name] * cohort["freesurfer"].map(factor)
    return factors


MOCA_ONE_POINT_ITEMS = ["TRAILS", "CUBE", "CLOCKCON", "CLOCKNO", "CLOCKHAN", "LION", "RHINO", "CAMEL",
                        "DIGFOR", "DIGBACK", "REPEAT1", "REPEAT2", "ABSTRAN", "ABSMEAS",
                        "DATE", "MONTH", "YEAR", "DAY", "PLACE", "CITY"]


def moca_from_items(table: pd.DataFrame) -> pd.Series:
    """MoCA total from the item responses, as ADNI scores it (no education point).

    Visuospatial/executive, naming, digit span, repetition, abstraction and orientation items
    score 1 each; letter tapping 1 if at most one error; serial 7s 3/2/1/0 for 4-5/2-3/1/0
    correct; fluency 1 for 11+ words; delayed recall 1 per word recalled without a cue.
    Empty when any item is missing.
    """
    needed = MOCA_ONE_POINT_ITEMS + [f"SERIAL{i}" for i in range(1, 6)] + [f"DELW{i}" for i in range(1, 6)] + ["LETTERS", "FFLUENCY"]
    if any(c not in table for c in needed):
        return pd.Series(np.nan, index=table.index)

    def correct(column: str, answer: str = "Correct") -> pd.Series:
        return (table[column] == answer).astype(float).where(table[column].notna())

    items = pd.concat([correct(c) for c in MOCA_ONE_POINT_ITEMS], axis=1).sum(axis=1, min_count=len(MOCA_ONE_POINT_ITEMS))
    serial = pd.concat([correct(f"SERIAL{i}") for i in range(1, 6)], axis=1).sum(axis=1, min_count=5)
    serial_points = pd.cut(serial, [-1, 0, 1, 3, 5], labels=[0, 1, 2, 3]).astype(float)
    letters = (pd.to_numeric(table["LETTERS"], errors="coerce") <= 1).astype(float).where(table["LETTERS"].notna())
    fluency = (pd.to_numeric(table["FFLUENCY"], errors="coerce") >= 11).astype(float).where(table["FFLUENCY"].notna())
    recall = pd.concat([correct(f"DELW{i}", "Correct with No Cue") for i in range(1, 6)], axis=1).sum(axis=1, min_count=5)
    return items + serial_points + letters + fluency + recall


def _numeric(table: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    out = table.copy()
    for c in columns:
        out[c] = pd.to_numeric(out[c], errors="coerce")
        out.loc[out[c] < 0, c] = np.nan  # ADNI codes -1/-4 as "not done"
    return out


def cognitive_scores(adni_dir: str, base: pd.DataFrame, codes=("sc", "bl")) -> pd.DataFrame:
    """Cognitive and functional scores nearest each participant's anchor date (one row per base row)."""
    out = pd.DataFrame(index=base.index)
    moca = _read(adni_dir, "MOCA")
    moca["MOCA"] = pd.to_numeric(moca["MOCA"], errors="coerce").fillna(moca_from_items(moca))
    sources = [
        ("MMSE", "VISDATE", {"MMSCORE": "mmse"}),
        (moca, "VISDATE", {"MOCA": "moca"}),
        ("ADAS", "VISDATE", {"TOTAL13": "adas_cog13"}),
        ("CDR", "VISDATE", {"CDRSB": "cdr_sb"}),
        ("FAQ", "VISDATE", {"FAQTOTAL": "faq"}),
    ]
    for table, date_col, columns in sources:
        data = _numeric(table if isinstance(table, pd.DataFrame) else _read(adni_dir, table), list(columns))
        picked = _nearest(base, data.dropna(subset=list(columns), how="all"), date_col, list(columns), codes)
        for src, name in columns.items():
            out[name] = picked[src].to_numpy()

    trials = ["AVTOT1", "AVTOT2", "AVTOT3", "AVTOT4", "AVTOT5"]
    nb = _numeric(_read(adni_dir, "NEUROBAT"), trials + ["AVDEL30MIN"])
    nb["ravlt_immediate"] = nb[trials].sum(axis=1, min_count=5)
    nb["ravlt_forgetting"] = nb["AVTOT5"] - nb["AVDEL30MIN"]
    picked = _nearest(base, nb.dropna(subset=["ravlt_immediate"]), "VISDATE", ["ravlt_immediate", "ravlt_forgetting"], codes)
    out["ravlt_immediate"] = picked["ravlt_immediate"].to_numpy()
    out["ravlt_forgetting"] = picked["ravlt_forgetting"].to_numpy()
    return out


def build_baseline_cohort(adni_dir: str) -> pd.DataFrame:
    base = baseline_visits(adni_dir)
    out = base.copy()

    demog = _read(adni_dir, "PTDEMOG")
    demog = _numeric(demog, ["PTEDUCAT"]).sort_values("VISDATE")
    per_rid = demog.groupby("RID").agg({"PTDOB": "first", "PTGENDER": "first", "PTEDUCAT": "first"})
    per_rid.index = per_rid.index.astype(int)
    dob = pd.to_datetime(out["rid"].map(per_rid["PTDOB"]), format="%m/%Y", errors="coerce") + pd.Timedelta(days=14)
    out["age"] = ((out["baseline_date"] - dob).dt.days / 365.25).round(1)
    out["sex"] = out["rid"].map(per_rid["PTGENDER"]).map({"Male": 1.0, "Female": 0.0})
    out["education_years"] = out["rid"].map(per_rid["PTEDUCAT"])

    cognitive = cognitive_scores(adni_dir, base)
    for name in cognitive.columns:
        out[name] = cognitive[name].to_numpy()

    apoe = _read(adni_dir, "APOERES").dropna(subset=["GENOTYPE"])
    apoe4 = apoe.groupby("RID")["GENOTYPE"].first().str.count("4").astype(float)
    apoe4.index = apoe4.index.astype(int)
    out["apoe4"] = out["rid"].map(apoe4)

    csf = _read(adni_dir, "UPENNBIOMK_ROCHE_ELECSYS").rename(
        columns={"ABETA42": "csf_abeta42", "PTAU": "csf_ptau181", "TAU": "csf_ttau"})
    picked = _nearest(base, csf.dropna(subset=["csf_abeta42"]), "EXAMDATE", list(ELECSYS_RANGE))
    for name, (low, high) in ELECSYS_RANGE.items():
        out[name] = picked[name].clip(low, high).to_numpy()
    out["plasma_ptau217"] = np.nan
    if os.path.exists(os.path.join(adni_dir, "UPENN_PLASMA_FUJIREBIO_QUANTERIX.csv")):
        plasma = _numeric(_read(adni_dir, "UPENN_PLASMA_FUJIREBIO_QUANTERIX"), ["pT217_F"])
        picked = _nearest(base, plasma.dropna(subset=["pT217_F"]), "EXAMDATE", ["pT217_F"])
        feature = FEATURE_BY_NAME["plasma_ptau217"]
        out["plasma_ptau217"] = picked["pT217_F"].clip(feature.low, feature.high).to_numpy()

    volumes = _freesurfer(adni_dir, base)
    for name in volumes.columns:
        out[name] = volumes[name].to_numpy()

    out["converted_24m"] = conversion_labels(adni_dir, base)
    out["converted_12m"] = conversion_labels(adni_dir, base, months=12)
    out.attrs["freesurfer_factors"] = calibrate_freesurfer(out)
    from ml.data.mri_regions import add_mri_measures  # imports this module
    out.attrs["region_factors"] = add_mri_measures(out, adni_dir)
    return out


def assign_nodes(cohort: pd.DataFrame, shares=NODE_SHARES) -> pd.Series:
    """Group whole ADNI sites into the federation nodes, largest sites first.

    Each site goes to the node furthest below its target share, so node sizes follow
    roughly 1/2, 1/3, 1/6 and no ADNI site is split between nodes.
    """
    node_ids = [s.site_id for s in SITES]
    counts = cohort["adni_site"].value_counts()
    sizes = sorted(counts.items(), key=lambda item: (-item[1], item[0]))  # ties broken by site number
    total = float(counts.sum())
    filled = dict.fromkeys(node_ids, 0.0)
    mapping: Dict[str, str] = {}
    for site, n in sizes:
        node = max(node_ids, key=lambda k: shares[node_ids.index(k)] * total - filled[k])
        mapping[site] = node
        filled[node] += n
    return cohort["adni_site"].map(mapping)


def to_site_records(cohort: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Split the cohort into per-node record tables in the synthetic-cohort layout."""
    cohort = cohort.assign(site_id=assign_nodes(cohort), subject_id=cohort["ptid"])
    columns = ["subject_id", "site_id", "diagnosis"] + [c for c in cohort.columns if c in _FEATURE_COLUMNS] + [
        "converted_24m", "phase", "adni_site", "freesurfer"] + (["converted_12m"] if "converted_12m" in cohort else [])
    return {node: rows[columns].reset_index(drop=True) for node, rows in cohort.groupby("site_id")}


def summary(cohort: pd.DataFrame, nodes: Optional[pd.Series] = None) -> Dict:
    """Aggregate counts only (no participant rows)."""
    table = cohort.groupby(["phase", "diagnosis"]).size().unstack(fill_value=0)
    mci = cohort[cohort["diagnosis"] == "MCI"]
    conv = mci.groupby("phase")["converted_24m"].agg(
        converters=lambda s: int((s == 1).sum()), stable=lambda s: int((s == 0).sum()),
        insufficient_follow_up=lambda s: int(s.isna().sum()))
    return {
        "participants": int(len(cohort)),
        "adni_sites": int(cohort["adni_site"].nunique()),
        "baseline_diagnosis_by_phase": table.astype(int).to_dict(orient="index"),
        "mci_24m_by_phase": conv.to_dict(orient="index"),
        "missing_fraction": {c: round(float(cohort[c].isna().mean()), 3) for c in _FEATURE_COLUMNS},
    }
