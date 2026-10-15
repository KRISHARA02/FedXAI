"""Simulated hospital for development: a read-only FHIR R4 view of synthetic registered patients.

Answers the requests hospital_service makes of a real FHIR server (Patient search and read, Observation search),
so the hospital workflow runs without one. Every patient and value is synthetic (ml/data/cohort.py
generate_demo_patients); none of it is a clinical finding. Each patient has yearly visits, the latest within the
last weeks, with vitals from the nursing desk, cognitive test scores, lab results and MRI measurements.
"""

from datetime import date, timedelta
from functools import lru_cache
from typing import Dict, List

import numpy as np

from backend.core.seed import DEMO_NAMES
from backend.services.hospital_service import CODES, EDUCATION_URL, LOINC, MRN_SYSTEM, VITALS
from ml.data.cohort import generate_demo_patients

NUM_PATIENTS = 30
CATEGORY = {"Cognitive": "survey", "Genetics & fluid": "laboratory", "MRI volumetry": "imaging",
            "MRI cortical thickness": "imaging"}


@lru_cache(maxsize=1)
def _hospital() -> Dict[str, dict]:
    from ml.data.cohort import FEATURE_BY_NAME

    rng = np.random.RandomState(2026)
    today = date.today()
    patients = {}
    for i, p in enumerate(generate_demo_patients(NUM_PATIENTS, seed=31)):
        fhir_id = f"hp{i + 1:03d}"
        names = DEMO_NAMES[int(p["sex"])]
        name = names[(i * 3 + 1) % len(names)]
        resource = {
            "resourceType": "Patient", "id": fhir_id,
            "identifier": [{"system": MRN_SYSTEM, "value": f"MRN{200001 + i}"}],
            "name": [{"text": name, "given": name.split()[:-1], "family": name.split()[-1]}],
            "gender": "male" if p["sex"] else "female",
            "birthDate": f"{p['birth_year']}-{1 + i % 12:02d}-{1 + i % 27:02d}",
            "extension": [{"url": EDUCATION_URL, "valueDecimal": float(p["education_years"])}],
        }
        observations: List[dict] = []
        recent = int(rng.randint(2, 25))  # the latest visit was a few days or weeks ago
        height = float(np.round(rng.normal(168 if p["sex"] else 155, 7)))
        for visit in p["visits"]:
            when = today - timedelta(days=recent + 30 * visit["months_ago"] + int(rng.randint(0, 10)))
            for feature, value in visit["values"].items():
                if feature not in CODES or value is None or value != value:
                    continue
                system, code, display, _ = CODES[feature]
                observations.append(_observation(fhir_id, len(observations), system, code, display, value,
                                                 FEATURE_BY_NAME[feature].unit, CATEGORY[FEATURE_BY_NAME[feature].group], when))
            vitals = {"systolic_bp": rng.normal(134, 14), "diastolic_bp": rng.normal(80, 9), "heart_rate": rng.normal(74, 9),
                      "temperature": rng.normal(36.8, 0.3), "height": height, "weight": rng.normal(68 if p["sex"] else 60, 9)}
            for feature, value in vitals.items():
                code, display, unit = VITALS[feature]
                observations.append(_observation(fhir_id, len(observations), LOINC, code, display, round(float(value), 1),
                                                 unit, "vital-signs", when))
        patients[fhir_id] = {"patient": resource, "observations": observations}
    return patients


def _observation(patient_id, n, system, code, display, value, unit, category, when) -> dict:
    return {
        "resourceType": "Observation", "id": f"{patient_id}-obs{n}", "status": "final",
        "category": [{"coding": [{"system": "http://terminology.hl7.org/CodeSystem/observation-category", "code": category}]}],
        "code": {"coding": [{"system": system, "code": code, "display": display}]},
        "subject": {"reference": f"Patient/{patient_id}"},
        "effectiveDateTime": when.isoformat(),
        "valueQuantity": {"value": float(value), "unit": unit},
    }


def _bundle(resources: List[dict]) -> dict:
    return {"resourceType": "Bundle", "type": "searchset", "total": len(resources),
            "entry": [{"resource": r} for r in resources]}


def handle(resource: str, params: dict) -> dict:
    hospital = _hospital()
    if resource == "Patient":
        name = params.get("name", "").lower()
        mrn = params.get("identifier", "").split("|")[-1].upper()
        found = [h["patient"] for h in hospital.values()
                 if (name and name in h["patient"]["name"][0]["text"].lower())
                 or (mrn and h["patient"]["identifier"][0]["value"].startswith(mrn))]
        return _bundle(found[:int(params.get("_count", 20))])
    if resource.startswith("Patient/"):
        patient = hospital.get(resource.split("/", 1)[1])
        if patient is None:
            raise ValueError("No such patient in the hospital record")
        return patient["patient"]
    if resource == "Observation":
        return _bundle(hospital.get(params.get("patient", ""), {}).get("observations", []))
    raise ValueError(f"Unsupported FHIR request: {resource}")
