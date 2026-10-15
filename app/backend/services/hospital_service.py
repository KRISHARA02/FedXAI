"""Hospital data: registered patients, vitals, lab results and test scores from the hospital's systems (FHIR R4).

The doctor never re-types what the hospital already recorded:

  1. search the hospital's patient register (FHIR Patient) and add the patient to this node's log;
  2. at each visit, import the latest results (FHIR Observation: vitals from the nursing desk, lab results,
     cognitive test scores, MRI measurements from radiology): a new visit is created with every value's source
     and date, and the assessment runs on it.

Transport: settings.HOSPITAL_FHIR_URL (the hospital's FHIR server, read-only, optional bearer token
FEDXAI_HOSPITAL_FHIR_TOKEN). Without it, the simulated hospital (hospital_sim.py) answers the same FHIR requests
with synthetic patients, so the workflow runs in development. The URL comes from configuration only, never from
a request.

Codes: CODES maps each model measurement to the Observation code that carries it (LOINC where a standard code
exists, otherwise the FedXAI code system). A hospital that uses other codes changes this table, nothing else.
"""

import json
import re
import urllib.parse
import urllib.request
from datetime import date
from typing import Dict, List, Optional, Tuple

from backend.core import audit
from backend.core.config import settings
from backend.core.database import get_connection

LOINC = "http://loinc.org"
FEDXAI = "http://fedxai.org/fhir/CodeSystem/measures"
EDUCATION_URL = "http://fedxai.org/fhir/StructureDefinition/education-years"
MRN_SYSTEM = "urn:hospital:mrn"
FHIR_ID = re.compile(r"^[A-Za-z0-9\-.]{1,64}$")

# model measurement -> (system, code, display, how long a result stays current for a new visit, in days)
CODES: Dict[str, Tuple[str, str, str, Optional[int]]] = {
    "mmse": (LOINC, "72107-6", "Mini-Mental State Examination total score", 90),
    "moca": (LOINC, "72172-0", "Montreal Cognitive Assessment total score", 90),
    "adas_cog13": (FEDXAI, "adas-cog13", "ADAS-Cog 13 total score", 90),
    "cdr_sb": (FEDXAI, "cdr-sb", "CDR sum of boxes", 90),
    "faq": (FEDXAI, "faq", "Functional Activities Questionnaire total", 90),
    "ravlt_immediate": (FEDXAI, "ravlt-immediate", "RAVLT immediate recall", 90),
    "ravlt_forgetting": (FEDXAI, "ravlt-forgetting", "RAVLT forgetting", 90),
    "apoe4": (FEDXAI, "apoe-e4-alleles", "APOE e4 allele count", None),  # genotype does not change
    "csf_abeta42": (FEDXAI, "csf-abeta42", "CSF amyloid beta 42", 365),
    "csf_ptau181": (FEDXAI, "csf-ptau181", "CSF phospho-tau 181", 365),
    "csf_ttau": (FEDXAI, "csf-ttau", "CSF total tau", 365),
    "plasma_ptau217": (FEDXAI, "plasma-ptau217", "Plasma phospho-tau 217", 365),
    "hippocampus": (FEDXAI, "mri-hippocampus", "Hippocampal volume (MRI)", 365),
    "entorhinal": (FEDXAI, "mri-entorhinal", "Entorhinal volume (MRI)", 365),
    "ventricles": (FEDXAI, "mri-ventricles", "Ventricular volume (MRI)", 365),
    "whole_brain": (FEDXAI, "mri-whole-brain", "Whole-brain volume (MRI)", 365),
    "amygdala": (FEDXAI, "mri-amygdala", "Amygdala volume (MRI)", 365),
    "icv": (FEDXAI, "mri-icv", "Intracranial volume (MRI)", 365),
    "entorhinal_thickness": (FEDXAI, "mri-entorhinal-thickness", "Entorhinal thickness (MRI)", 365),
    "parahippocampal_thickness": (FEDXAI, "mri-parahippocampal-thickness", "Parahippocampal thickness (MRI)", 365),
    "fusiform_thickness": (FEDXAI, "mri-fusiform-thickness", "Fusiform thickness (MRI)", 365),
    "inferior_temporal_thickness": (FEDXAI, "mri-inferior-temporal-thickness", "Inferior temporal thickness (MRI)", 365),
    "middle_temporal_thickness": (FEDXAI, "mri-middle-temporal-thickness", "Middle temporal thickness (MRI)", 365),
    "precuneus_thickness": (FEDXAI, "mri-precuneus-thickness", "Precuneus thickness (MRI)", 365),
    "inferior_parietal_thickness": (FEDXAI, "mri-inferior-parietal-thickness", "Inferior parietal thickness (MRI)", 365),
}
# vitals are shown in the patient's log; they are not model inputs
VITALS: Dict[str, Tuple[str, str, str]] = {
    "systolic_bp": ("8480-6", "Systolic blood pressure", "mmHg"),
    "diastolic_bp": ("8462-4", "Diastolic blood pressure", "mmHg"),
    "heart_rate": ("8867-4", "Heart rate", "/min"),
    "temperature": ("8310-5", "Body temperature", "Cel"),
    "height": ("8302-2", "Body height", "cm"),
    "weight": ("29463-7", "Body weight", "kg"),
}
VITALS_CURRENT_DAYS = 30
# FHIR observation category -> what the doctor sees as the value's source
SOURCE_LABELS = {"survey": "Hospital cognitive testing", "laboratory": "Hospital laboratory",
                 "imaging": "Hospital radiology (MRI)", "vital-signs": "Hospital nursing desk"}


class HospitalError(Exception):
    pass


def _fetch(resource: str, params: Optional[dict] = None) -> dict:
    """GET one FHIR resource or search from the hospital (or the simulated hospital)."""
    if not settings.HOSPITAL_FHIR_URL:
        if settings.ENVIRONMENT != "development":  # never show synthetic patients outside development
            raise HospitalError("No hospital system is configured (FEDXAI_HOSPITAL_FHIR_URL).")
        from backend.services import hospital_sim
        try:
            return hospital_sim.handle(resource, params or {})
        except ValueError as exc:
            raise HospitalError(str(exc)) from exc
    url = settings.HOSPITAL_FHIR_URL.rstrip("/") + "/" + resource
    if params:
        url += "?" + urllib.parse.urlencode(params)
    headers = {"Accept": "application/fhir+json"}
    if settings.HOSPITAL_FHIR_TOKEN:
        headers["Authorization"] = f"Bearer {settings.HOSPITAL_FHIR_TOKEN}"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=20) as response:
            return json.load(response)
    except Exception as exc:  # network or server problem: tell the doctor, never guess values
        raise HospitalError(f"The hospital system could not be reached ({exc.__class__.__name__}).") from exc


def _entries(bundle: dict) -> List[dict]:
    return [e["resource"] for e in bundle.get("entry", []) if "resource" in e]


def _patient_summary(p: dict) -> dict:
    name = (p.get("name") or [{}])[0]
    text = name.get("text") or " ".join(name.get("given", []) + [name.get("family", "")]).strip()
    mrn = next((i["value"] for i in p.get("identifier", []) if i.get("system") == MRN_SYSTEM), p["id"])
    education = next((e.get("valueDecimal") for e in p.get("extension", []) if e.get("url") == EDUCATION_URL), None)
    return {"fhir_id": p["id"], "mrn": mrn, "name": text, "sex": 1 if p.get("gender") == "male" else 0,
            "birth_year": int(p["birthDate"][:4]) if p.get("birthDate") else None, "education_years": education}


def search_patients(text: str, user: dict) -> List[dict]:
    """The hospital's registered patients matching a name or MRN, with this node's patient id if already added."""
    text = text.strip()
    if len(text) < 2:
        return []
    params = {"identifier": f"{MRN_SYSTEM}|{text}"} if text.upper().startswith("MRN") else {"name": text}
    found = [_patient_summary(p) for p in _entries(_fetch("Patient", {**params, "_count": 20}))]
    with get_connection() as conn:
        known = {r["hospital_ref"]: r["id"] for r in conn.execute(
            "SELECT id, hospital_ref FROM patients WHERE hospital_ref IS NOT NULL").fetchall()}
    for p in found:
        p["patient_id"] = known.get(p["fhir_id"])
    audit.record(user["username"], "hospital_patients_searched", None, results=len(found))
    return found


def enroll(fhir_id: str, user: dict, education_years: Optional[float] = None) -> dict:
    """Add a hospital patient to this node's log (idempotent). Returns the local patient."""
    from backend.services.clinical_service import create_patient, get_patient

    if not FHIR_ID.match(fhir_id):
        raise ValueError("Invalid hospital patient id")
    with get_connection() as conn:
        row = conn.execute("SELECT id FROM patients WHERE hospital_ref = ?", (fhir_id,)).fetchone()
    if row:
        return get_patient(row["id"], user)
    p = _patient_summary(_fetch(f"Patient/{fhir_id}"))
    education = education_years if education_years is not None else p["education_years"]
    if education is None or p["birth_year"] is None:
        raise ValueError("The hospital record has no years of education or date of birth; enter them to add the patient")
    patient = create_patient({"patient_code": p["mrn"], "full_name": p["name"], "sex": p["sex"],
                              "birth_year": p["birth_year"], "education_years": float(education)}, user)
    with get_connection() as conn:
        conn.execute("UPDATE patients SET hospital_ref = ? WHERE id = ?", (fhir_id, patient["id"]))
    audit.record(user["username"], "hospital_patient_enrolled", f"patient:{patient['id']}", hospital_ref=fhir_id)
    return get_patient(patient["id"], user, log_access=False)


def _code_of(observation: dict) -> Tuple[str, str]:
    coding = (observation.get("code", {}).get("coding") or [{}])[0]
    return coding.get("system", ""), coding.get("code", "")


def latest_results(fhir_id: str, today: Optional[date] = None) -> Tuple[Dict[str, float], Dict[str, dict], Dict[str, float]]:
    """(model values, where each came from, vitals): the newest final result per measurement that is still current."""
    today = today or date.today()
    by_code = {(system, code): name for name, (system, code, _, _) in CODES.items()}
    vitals_by_code = {(LOINC, code): name for name, (code, _, _) in VITALS.items()}
    newest: Dict[str, Tuple[date, dict]] = {}
    for obs in _entries(_fetch("Observation", {"patient": fhir_id, "_count": 500})):
        if obs.get("status") not in ("final", "amended", "corrected") or "valueQuantity" not in obs:
            continue
        name = by_code.get(_code_of(obs)) or vitals_by_code.get(_code_of(obs))
        when = obs.get("effectiveDateTime", "")[:10]
        if not name or not when:
            continue
        when = date.fromisoformat(when)
        if when > today:
            continue
        if name not in newest or when > newest[name][0]:
            newest[name] = (when, obs)
    values, provenance, vitals = {}, {}, {}
    for name, (when, obs) in newest.items():
        if name in VITALS:
            if (today - when).days <= VITALS_CURRENT_DAYS:
                vitals[name] = float(obs["valueQuantity"]["value"])
            continue
        current = CODES[name][3]
        if current is not None and (today - when).days > current:
            continue  # too old to describe the patient today
        values[name] = float(obs["valueQuantity"]["value"])
        category = ((obs.get("category") or [{}])[0].get("coding") or [{}])[0].get("code", "")
        provenance[name] = {"source": SOURCE_LABELS.get(category, "Hospital record"), "date": when.isoformat()}
    return values, provenance, vitals


def import_latest(patient_id: int, user: dict) -> dict:
    """Create today's visit from the hospital's current results for this patient."""
    from backend.services.clinical_service import NotFound, add_visit

    with get_connection() as conn:
        row = conn.execute("SELECT hospital_ref FROM patients WHERE id = ?", (patient_id,)).fetchone()
    if row is None:
        raise NotFound(f"Patient {patient_id} not found")
    if not row["hospital_ref"]:
        raise ValueError("This patient was registered here by hand and is not linked to a hospital record")
    values, provenance, vitals = latest_results(row["hospital_ref"])
    if not values:
        raise ValueError("The hospital has no current results for this patient (tests, labs or MRI)")
    visit = add_visit(patient_id, date.today().isoformat(), values, user, vitals=vitals, provenance=provenance)
    audit.record(user["username"], "hospital_results_imported", f"visit:{visit['id']}", patient_id=patient_id,
                 measurements=len(values), vitals=len(vitals))
    return visit
