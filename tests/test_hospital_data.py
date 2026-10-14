"""Hospital data: find a registered patient, add them to the log, import their current results (FHIR)."""

import pytest
from fastapi.testclient import TestClient

from backend.core.config import settings
from backend.services import hospital_service
from backend.services.clinical_service import progress_alerts


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    original = settings.DATA_DIR
    settings.DATA_DIR = str(tmp_path_factory.mktemp("node"))
    from backend import main

    with TestClient(main.app) as test_client:
        yield test_client
    settings.DATA_DIR = original
    main._rate_limit_store.clear()


@pytest.fixture(scope="module")
def clinician(client):
    token = client.post("/api/auth/login", json={"username": "dr.rao", "password": settings.DEMO_PASSWORD}).json()["token"]
    return {"Authorization": f"Bearer {token}"}


def test_search_enroll_and_import_from_the_hospital(client, clinician):
    found = client.get("/api/hospital/patients", params={"search": "MRN2000"}, headers=clinician).json()
    assert found and all(p["mrn"].startswith("MRN2000") and p["patient_id"] is None for p in found)
    hp = found[0]

    first = client.post(f"/api/hospital/patients/{hp['fhir_id']}/enroll", json={}, headers=clinician)
    assert first.status_code == 201
    patient = first.json()
    assert patient["patient_code"] == hp["mrn"] and patient["hospital_ref"] == hp["fhir_id"]
    again = client.post(f"/api/hospital/patients/{hp['fhir_id']}/enroll", json={}, headers=clinician).json()
    assert again["id"] == patient["id"]  # adding twice keeps one log entry
    assert client.get("/api/hospital/patients", params={"search": hp["mrn"]}, headers=clinician).json()[0]["patient_id"] == patient["id"]

    response = client.post(f"/api/patients/{patient['id']}/hospital-import", headers=clinician)
    assert response.status_code == 201, response.text
    visit = response.json()
    assert visit["values"].get("mmse") is not None and visit["values"].get("hippocampus") is not None
    assert visit["provenance"]["mmse"]["source"] == "Hospital cognitive testing" and visit["provenance"]["hippocampus"]["date"]
    assert {"systolic_bp", "heart_rate", "weight"} <= set(visit["vitals"])  # vitals from the nursing desk

    # a patient registered by hand has no hospital record to import from
    manual = client.post("/api/patients", json={"patient_code": "P-9999", "full_name": "Test Person", "sex": 1,
                                                "birth_year": 1950, "education_years": 12}, headers=clinician).json()
    assert client.post(f"/api/patients/{manual['id']}/hospital-import", headers=clinician).status_code == 400


def test_bad_hospital_ids_and_missing_hospital_outside_development(client, clinician, monkeypatch):
    assert client.post("/api/hospital/patients/..%2Fetc/enroll", json={}, headers=clinician).status_code in (404, 422)
    monkeypatch.setattr(settings, "ENVIRONMENT", "production")
    with pytest.raises(hospital_service.HospitalError):  # never synthetic patients outside development
        hospital_service.search_patients("MRN", {"username": "t"})


def test_progress_alerts_flag_a_patient_getting_worse():
    visits = [{"id": 1, "visit_date": "2025-01-10", "values": {"mmse": 27}},
              {"id": 2, "visit_date": "2026-01-10", "values": {"mmse": 23}}]
    result = lambda stage, risk: {"results": {"staging": {"category": stage}, "progression": {"risk": risk}}}
    assessments = [{"visit_id": 2, "result": result("MCI", 0.55)}, {"visit_id": 1, "result": result("CN", 0.30)}]
    messages = [a["message"] for a in progress_alerts(visits, assessments)]
    assert any("normal cognition to mild cognitive impairment" in m for m in messages)
    assert any("rose from 30% to 55%" in m for m in messages)
    assert any("MMSE fell from 27 to 23" in m for m in messages)
    assert progress_alerts(visits[:1], assessments) == []
