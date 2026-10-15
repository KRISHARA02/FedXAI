"""Structured clinical parameters (PRD section 4.3) and the synthetic multi-site cohort.

Every value produced here is synthetic. The generator exists so the pipeline, the
federation and the interface can be developed without any real patient record
(PRD section 4.4, "Synthetic - Development"). None of its numbers are clinical findings.
"""

import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Feature:
    name: str
    label: str
    unit: str
    group: str
    low: float
    high: float
    required: bool = False
    volumetric: bool = False


FEATURES: List[Feature] = [
    Feature("age", "Age", "years", "Demographics", 40, 105, required=True),
    Feature("sex", "Sex", "0 = female, 1 = male", "Demographics", 0, 1, required=True),
    Feature("education_years", "Years of education", "years", "Demographics", 0, 25, required=True),
    Feature("mmse", "MMSE", "score / 30", "Cognitive", 0, 30, required=True),
    Feature("moca", "MoCA", "score / 30", "Cognitive", 0, 30),
    Feature("adas_cog13", "ADAS-Cog 13", "score / 85", "Cognitive", 0, 85),
    Feature("cdr_sb", "CDR sum of boxes", "score / 18", "Cognitive", 0, 18),
    Feature("faq", "FAQ", "score / 30", "Cognitive", 0, 30),
    Feature("ravlt_immediate", "RAVLT immediate recall", "words / 75", "Cognitive", 0, 75),
    Feature("ravlt_forgetting", "RAVLT forgetting", "words", "Cognitive", -5, 15),
    Feature("apoe4", "APOE e4 alleles", "count (0-2)", "Genetics & fluid", 0, 2),
    Feature("csf_abeta42", "CSF Abeta42", "pg/mL", "Genetics & fluid", 100, 3000),
    Feature("csf_ptau181", "CSF p-tau181", "pg/mL", "Genetics & fluid", 5, 200),
    Feature("csf_ttau", "CSF total tau", "pg/mL", "Genetics & fluid", 50, 1500),
    Feature("plasma_ptau217", "Plasma p-tau217", "pg/mL", "Genetics & fluid", 0, 5),
    Feature("hippocampus", "Hippocampal volume", "mm3", "MRI volumetry", 1500, 12000, volumetric=True),
    Feature("entorhinal", "Entorhinal volume", "mm3", "MRI volumetry", 800, 7000, volumetric=True),
    Feature("ventricles", "Ventricular volume", "mm3", "MRI volumetry", 3000, 250000, volumetric=True),
    Feature("whole_brain", "Whole-brain volume", "mm3", "MRI volumetry", 500000, 1600000, volumetric=True),
    Feature("amygdala", "Amygdala volume", "mm3", "MRI volumetry", 1000, 6000, volumetric=True),
    Feature("icv", "Intracranial volume", "mm3", "MRI volumetry", 900000, 2300000),
    # Mean cortical thickness of left and right hemisphere, FreeSurfer (aparc) regions where
    # Alzheimer's disease thins the cortex early. Not scaled to head size.
    Feature("entorhinal_thickness", "Entorhinal thickness", "mm", "MRI cortical thickness", 1.0, 5.0),
    Feature("parahippocampal_thickness", "Parahippocampal thickness", "mm", "MRI cortical thickness", 1.0, 5.0),
    Feature("fusiform_thickness", "Fusiform thickness", "mm", "MRI cortical thickness", 1.0, 5.0),
    Feature("inferior_temporal_thickness", "Inferior temporal thickness", "mm", "MRI cortical thickness", 1.0, 5.0),
    Feature("middle_temporal_thickness", "Middle temporal thickness", "mm", "MRI cortical thickness", 1.0, 5.0),
    Feature("precuneus_thickness", "Precuneus thickness", "mm", "MRI cortical thickness", 1.0, 5.0),
    Feature("inferior_parietal_thickness", "Inferior parietal thickness", "mm", "MRI cortical thickness", 1.0, 5.0),
]

FEATURE_BY_NAME: Dict[str, Feature] = {f.name: f for f in FEATURES}

# ICV is the normalisation denominator, not a predictor (PRD 4.3).
MODEL_FEATURES: List[str] = [f.name for f in FEATURES if f.name != "icv"]
# The inputs of models trained before amygdala volume and cortical thickness were added.
LEGACY_MODEL_FEATURES: List[str] = [
    "age", "sex", "education_years", "mmse", "moca", "adas_cog13", "cdr_sb", "faq", "ravlt_immediate",
    "ravlt_forgetting", "apoe4", "csf_abeta42", "csf_ptau181", "csf_ttau", "plasma_ptau217",
    "hippocampus", "entorhinal", "ventricles", "whole_brain",
]
VOLUMETRIC_FEATURES: List[str] = [f.name for f in FEATURES if f.volumetric]
REQUIRED_FEATURES: List[str] = [f.name for f in FEATURES if f.required]

THICKNESS_FEATURES: List[str] = [f.name for f in FEATURES if f.group == "MRI cortical thickness"]

DIAGNOSES = ["CN", "MCI", "AD"]

# Synthetic cortical thickness: (cognitively normal mean in mm, thinning per unit of severity).
THICKNESS_PROFILE = {
    "entorhinal_thickness": (3.25, 0.17),
    "parahippocampal_thickness": (2.65, 0.10),
    "fusiform_thickness": (2.65, 0.08),
    "inferior_temporal_thickness": (2.72, 0.09),
    "middle_temporal_thickness": (2.72, 0.09),
    "precuneus_thickness": (2.27, 0.07),
    "inferior_parietal_thickness": (2.33, 0.08),
}


@dataclass(frozen=True)
class SiteProfile:
    site_id: str
    name: str
    scanner: str
    num_subjects: int
    diagnosis_mix: tuple  # proportions of CN, MCI, AD
    education_mean: float
    # Segmentation/scanner bias applied to brain volumes, but not to ICV.
    volume_bias: Dict[str, float]
    missing_rates: Dict[str, float]
    location: str = ""
    # Heterogeneity knobs for the FedXAI-Adaptive experiments (scripts/fedxai_adaptive_experiments.py);
    # the defaults reproduce the original cohort exactly.
    age_mean: float = 73.0
    conversion_shift: float = 0.0  # added to the MCI -> AD conversion logit


SITES: List[SiteProfile] = [
    SiteProfile(
        site_id="hospital_a",
        name="Hospital A - Memory Clinic",
        scanner="3T Siemens",
        num_subjects=900,
        diagnosis_mix=(0.30, 0.50, 0.20),
        education_mean=15.0,
        volume_bias={"hippocampus": 1.00, "entorhinal": 1.00, "ventricles": 1.00, "whole_brain": 1.00},
        missing_rates={"moca": 0.15, "ravlt": 0.10, "csf": 0.45, "plasma": 0.70, "mri": 0.05},
        location="Ghaziabad, Uttar Pradesh",
    ),
    SiteProfile(
        site_id="hospital_b",
        name="Hospital B - Neurology Department",
        scanner="1.5T GE",
        num_subjects=600,
        diagnosis_mix=(0.25, 0.50, 0.25),
        education_mean=13.5,
        volume_bias={"hippocampus": 0.90, "entorhinal": 1.08, "ventricles": 1.12, "whole_brain": 0.96},
        missing_rates={"moca": 0.35, "ravlt": 0.20, "csf": 0.60, "plasma": 0.85, "mri": 0.10},
        location="New Delhi, Delhi",
    ),
    SiteProfile(
        site_id="hospital_c",
        name="Hospital C - District Hospital",
        scanner="3T Philips",
        num_subjects=300,
        diagnosis_mix=(0.30, 0.55, 0.15),
        education_mean=10.5,
        volume_bias={"hippocampus": 1.07, "entorhinal": 0.93, "ventricles": 0.92, "whole_brain": 1.03},
        missing_rates={"moca": 0.55, "ravlt": 0.40, "csf": 0.75, "plasma": 0.95, "mri": 0.20},
        location="Meerut, Uttar Pradesh",
    ),
]

SITE_BY_ID: Dict[str, SiteProfile] = {s.site_id: s for s in SITES}


def _simulate_subject(rng: np.random.RandomState, site: SiteProfile, diagnosis: str) -> Dict[str, float]:
    """Draw one subject's latent state (severity, amyloid) and baseline demographics."""
    age = float(np.clip(rng.normal(site.age_mean, 7), 55, 92))
    sex = int(rng.rand() < 0.48)
    education = float(np.clip(np.round(rng.normal(site.education_mean, 3.0)), 4, 22))
    apoe4 = int(rng.choice([0, 1, 2], p=[0.62, 0.31, 0.07] if diagnosis == "CN" else [0.40, 0.44, 0.16]))

    amyloid_p = {"CN": 0.25, "MCI": 0.50, "AD": 0.90}[diagnosis] + 0.10 * apoe4
    amyloid = int(rng.rand() < min(amyloid_p, 0.97))

    converted = np.nan
    if diagnosis == "MCI":
        logit = -1.8 + site.conversion_shift + 1.3 * amyloid + 0.35 * apoe4 + 0.04 * (age - 73)
        converted = int(rng.rand() < 1 / (1 + np.exp(-logit)))
        severity = rng.normal(1.55 if converted else 1.05, 0.35)
    elif diagnosis == "CN":
        severity = rng.normal(0.1, 0.25)
    else:
        severity = rng.normal(2.6, 0.45)

    return {
        "age": age,
        "sex": sex,
        "education_years": education,
        "apoe4": apoe4,
        "amyloid": amyloid,
        "severity": float(severity),
        "converted_24m": converted,
    }


def _measure(rng: np.random.RandomState, site: SiteProfile, latent: Dict[str, float]) -> Dict[str, Optional[float]]:
    """Produce the measurements a memory clinic would record for a subject's latent state."""
    s = latent["severity"]
    age = latent["age"]
    amyloid = latent["amyloid"]
    # Cognitive reserve: better education hides impairment on cognitive tests.
    reserve = 0.12 * (latent["education_years"] - 14)

    icv = rng.normal(1_580_000 if latent["sex"] else 1_400_000, 110_000)
    head = icv / 1_500_000
    age_c = age - 73

    values = {
        "age": age,
        "sex": latent["sex"],
        "education_years": latent["education_years"],
        "apoe4": latent["apoe4"],
        "mmse": 29.2 - 2.6 * s + reserve + rng.normal(0, 1.2),
        "moca": 27.5 - 3.3 * s + 1.1 * reserve + rng.normal(0, 1.6),
        "adas_cog13": 9 + 9.5 * s - 0.8 * reserve + rng.normal(0, 3.5),
        "cdr_sb": max(0.0, 0.1 + 1.9 * s + rng.normal(0, 0.7)),
        "faq": max(0.0, 0.3 + 4.2 * s * s / 2.5 + rng.normal(0, 2.0)),
        "ravlt_immediate": 47 - 8.5 * s + 1.2 * reserve + rng.normal(0, 6),
        "ravlt_forgetting": 3.2 + 1.3 * s + rng.normal(0, 1.8),
        "csf_abeta42": rng.normal(640, 140) if amyloid else rng.normal(1300, 280),
        "csf_ptau181": 14 + 7 * s + 11 * amyloid + rng.normal(0, 5),
        "csf_ttau": 190 + 75 * s + 60 * amyloid + rng.normal(0, 45),
        "plasma_ptau217": 0.15 + 0.12 * s + 0.35 * amyloid + rng.normal(0, 0.08),
        "hippocampus": head * (7600 - 780 * s - 42 * age_c) * site.volume_bias["hippocampus"] + rng.normal(0, 420),
        "entorhinal": head * (3900 - 420 * s - 18 * age_c) * site.volume_bias["entorhinal"] + rng.normal(0, 330),
        "ventricles": head * (30000 + 10500 * s + 1300 * age_c) * site.volume_bias["ventricles"] + rng.normal(0, 7000),
        "whole_brain": head * (1_060_000 - 26_000 * s - 3_500 * age_c) * site.volume_bias["whole_brain"] + rng.normal(0, 30_000),
        "amygdala": head * (2900 - 300 * s - 14 * age_c) * site.volume_bias["hippocampus"] + rng.normal(0, 260),
        "icv": icv,
    }
    # Cortical thickness (mm): no head-size scaling; the entorhinal cortex thins first.
    for name, (base, per_severity) in THICKNESS_PROFILE.items():
        values[name] = base - per_severity * s - 0.006 * age_c + rng.normal(0, 0.14)

    for name, value in values.items():
        feature = FEATURE_BY_NAME[name]
        values[name] = float(np.clip(value, feature.low, feature.high))
    # Round to the precision a clinic would report.
    for name in ("mmse", "moca", "adas_cog13", "ravlt_immediate", "ravlt_forgetting", "education_years",
                 "csf_abeta42", "csf_ptau181", "csf_ttau", "hippocampus", "entorhinal", "ventricles", "whole_brain",
                 "amygdala", "icv"):
        values[name] = float(np.round(values[name]))
    for name in THICKNESS_PROFILE:
        values[name] = float(np.round(values[name], 2))
    values["faq"] = float(np.round(values["faq"]))
    values["plasma_ptau217"] = float(np.round(values["plasma_ptau217"], 2))
    values["cdr_sb"] = float(np.round(values["cdr_sb"] * 2) / 2)

    # Realistic missingness: CSF needs a lumbar puncture, plasma p-tau217 is new, etc.
    rates = site.missing_rates
    groups = {
        "moca": ["moca"],
        "ravlt": ["ravlt_immediate", "ravlt_forgetting"],
        "csf": ["csf_abeta42", "csf_ptau181", "csf_ttau"],
        "plasma": ["plasma_ptau217"],
        "mri": VOLUMETRIC_FEATURES + ["icv"] + THICKNESS_FEATURES,
    }
    for group, names in groups.items():
        if rng.rand() < rates[group]:
            for name in names:
                values[name] = None
    return values


def converted_within_12m(latent: Dict[str, float]) -> float:
    """Synthetic 12-month label: converters with the more advanced impairment convert in the first year.

    Derived from the drawn severity, not from a new random draw, so every other value of the cohort is unchanged.
    About half of the 24-month converters, as in ADNI (134 of 252 MCI converters within 12 months)."""
    converted = latent["converted_24m"]
    if converted != converted:  # NaN: not MCI
        return np.nan
    return float(converted == 1 and latent["severity"] >= 1.55)


def generate_site_cohort(site: SiteProfile, seed: int = 42) -> pd.DataFrame:
    """Generate one site's baseline records: measurements, diagnosis and 24-month conversion label."""
    rng = np.random.RandomState(seed + (ord(site.site_id[-1]) - ord("a")) * 1000)  # a, b, c -> 0, 1, 2
    prefix = site.site_id[-1].upper()
    rows = []
    for i in range(site.num_subjects):
        diagnosis = str(rng.choice(DIAGNOSES, p=site.diagnosis_mix))
        latent = _simulate_subject(rng, site, diagnosis)
        row = {"subject_id": f"S{prefix}-{i + 1:04d}", "site_id": site.site_id, "diagnosis": diagnosis}
        row.update(_measure(rng, site, latent))
        row["converted_24m"] = latent["converted_24m"]
        row["converted_12m"] = converted_within_12m(latent)
        rows.append(row)
    return pd.DataFrame(rows)


def site_data_path(site_id: str, data_dir: str = "data") -> str:
    return os.path.join(data_dir, "sites", site_id, "records.csv")


def load_site_records(site_id: str, data_dir: str = "data", seed: int = 42) -> pd.DataFrame:
    """Load a site's local records, generating the synthetic cohort on first use."""
    path = site_data_path(site_id, data_dir)
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        generate_site_cohort(SITE_BY_ID[site_id], seed=seed).to_csv(path, index=False)
    records = pd.read_csv(path)
    missing = [name for name in MODEL_FEATURES if name not in records]
    if missing:
        raise ValueError(f"{path} was built before the model used {', '.join(missing)}. Rebuild the site files: "
                         "python -m scripts.build_adni_cohort for ADNI, or delete the sites folder for the synthetic cohort.")
    return records


def generate_demo_patients(num_patients: int = 10, seed: int = 7) -> List[Dict]:
    """Synthetic patients with 2-3 visits each, for the clinician screens of one node.

    Visits are 12 months apart; subjects who will convert decline faster between visits.
    """
    rng = np.random.RandomState(seed)
    site = SITE_BY_ID["hospital_a"]
    patients = []
    for i in range(num_patients):
        diagnosis = "MCI" if i < num_patients - 2 else str(rng.choice(["CN", "AD"]))
        latent = _simulate_subject(rng, site, diagnosis)
        num_visits = int(rng.choice([2, 3]))
        yearly_decline = 0.35 if latent["converted_24m"] == 1 else 0.08
        start_severity = latent["severity"] - yearly_decline * (num_visits - 1)
        visits = []
        for v in range(num_visits):
            state = dict(latent)
            state["severity"] = start_severity + yearly_decline * v
            state["age"] = latent["age"] - (num_visits - 1 - v)
            measurements = _measure(rng, site, state)
            measurements["age"] = round(state["age"])
            visits.append({"months_ago": 12 * (num_visits - 1 - v), "clinical_stage": diagnosis, "values": measurements})
        patients.append({
            "patient_code": f"P-{1001 + i}",
            "sex": latent["sex"],
            "birth_year": 2026 - int(round(latent["age"])),
            "education_years": latent["education_years"],
            "visits": visits,
        })
    return patients
