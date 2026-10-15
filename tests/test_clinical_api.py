"""Clinical node API: sign-in, roles, assessment workflow and audit log (FR-08 to FR-13, FR-19, NFR-01)."""

import time

import pytest
from fastapi.testclient import TestClient

from backend.core import audit
from backend.core.config import settings
from backend.core.database import get_connection
from ml.data.cohort import generate_demo_patients


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    original = settings.DATA_DIR
    settings.DATA_DIR = str(tmp_path_factory.mktemp("node"))
    from backend import main

    with TestClient(main.app) as test_client:
        yield test_client
    settings.DATA_DIR = original
    # This module makes many requests; do not leave later test modules rate-limited.
    main._rate_limit_store.clear()


def login(client, username):
    response = client.post("/api/auth/login", json={"username": username, "password": settings.DEMO_PASSWORD})
    assert response.status_code == 200
    return {"Authorization": f"Bearer {response.json()['token']}"}


@pytest.fixture(scope="module")
def admin(client):
    return login(client, "admin")


@pytest.fixture(scope="module")
def clinician(client):
    return login(client, "dr.rao")


@pytest.fixture(scope="module")
def trained(client, admin):
    """Train and activate a progression and a staging model through the API."""
    for task in ("progression", "staging"):
        run = client.post("/api/consortium/runs", json={"task": task, "rounds": 3}, headers=admin).json()
        deadline = time.time() + 120
        while client.get(f"/api/consortium/runs/{run['run_id']}", headers=admin).json()["status"] == "running":
            assert time.time() < deadline
            time.sleep(0.5)
        run = client.get(f"/api/consortium/runs/{run['run_id']}", headers=admin).json()
        assert run["status"] == "completed" and run["model_status"] == "released", run
        assert client.post(f"/api/model-versions/{run['model_version']}/activate", headers=admin).status_code == 200


def mci_visit(client, headers):
    """Latest visit of a demo patient generated with MCI (clinicians no longer record a stage)."""
    mci = {p["patient_code"] for p in generate_demo_patients() if p["visits"][-1]["clinical_stage"] == "MCI"}
    patients = client.get("/api/patients", headers=headers).json()
    summary = next(p for p in patients if p["patient_code"] in mci)
    patient = client.get(f"/api/patients/{summary['id']}", headers=headers).json()
    return patient, patient["visits"][-1]


def test_sign_in_is_required(client):
    assert client.get("/api/patients").status_code == 401
    assert client.get("/api/patients", headers={"Authorization": "Bearer not-a-session"}).status_code == 401
    assert client.post("/api/auth/login", json={"username": "admin", "password": "wrong"}).status_code == 401


def test_roles(client, clinician):
    assert client.post("/api/consortium/runs", json={}, headers=clinician).status_code == 403
    assert client.get("/api/audit", headers=clinician).status_code == 403
    assert client.post("/api/model-versions/progression-v1/activate", headers=clinician).status_code == 403


def test_assessment_needs_an_active_model(client, clinician):
    _, visit = mci_visit(client, clinician)
    if client.get("/api/overview", headers=clinician).json()["active_models"]["progression"] is None:
        response = client.post(f"/api/visits/{visit['id']}/assessments", headers=clinician)
        assert response.status_code == 422 and "active" in response.json()["detail"]


def test_full_assessment_workflow(client, clinician, trained):
    patient, visit = mci_visit(client, clinician)
    started = time.perf_counter()
    response = client.post(f"/api/visits/{visit['id']}/assessments", headers=clinician)
    elapsed = time.perf_counter() - started
    assert response.status_code == 201, response.text
    assert elapsed < 5.0  # NFR-01

    result = response.json()["result"]["results"]["progression"]
    assert 0.0 <= result["risk"] <= 1.0 and 0.0 <= result["confidence"] <= 1.0
    contributions = [c["contribution"] for c in result["contributions"]]
    assert contributions == sorted(contributions, key=abs, reverse=True)
    assert sum(contributions) == pytest.approx(result["probabilities"]["pMCI"] - result["baseline"], abs=1e-3)
    assert result["summary"].startswith(("Higher risk of progressing", "Lower risk of progressing"))

    assessment_id = response.json()["id"]
    fb = client.post(f"/api/assessments/{assessment_id}/feedback", json={"feedback": "uncertain", "note": "repeat CSF"}, headers=clinician)
    assert fb.json()["feedback"] == "uncertain"
    report = client.get(f"/api/assessments/{assessment_id}/report", headers=clinician)
    assert report.status_code == 200 and "attachment" in report.headers["content-disposition"]
    for text in (patient["patient_code"], result["model_version"], "Research prototype", "uncertain"):
        assert text in report.text


def test_patients_have_names_and_train_by_default(client, clinician):
    body = {"patient_code": "P-NAME-1", "sex": 1, "birth_year": 1950, "education_years": 10}
    assert client.post("/api/patients", json=body, headers=clinician).status_code == 422  # a name is required
    created = client.post("/api/patients", json={**body, "full_name": "Ravi Shankar"}, headers=clinician).json()
    assert created["full_name"] == "Ravi Shankar" and created["consent_ai"] == created["consent_training"] == 1
    found = client.get("/api/patients?search=shankar", headers=clinician).json()
    assert [p["patient_code"] for p in found] == ["P-NAME-1"]
    assert all(p["full_name"] for p in client.get("/api/patients", headers=clinician).json() if p["patient_code"].startswith("P-10"))


def test_assessment_lists(client, clinician, trained):
    _, visit = mci_visit(client, clinician)
    new = client.post(f"/api/visits/{visit['id']}/assessments", headers=clinician).json()
    listed = client.get("/api/assessments", headers=clinician).json()
    assert listed[0]["id"] == new["id"] and listed[0]["risk"] == new["result"]["results"]["progression"]["risk"]
    assert new["id"] in [a["id"] for a in client.get("/api/assessments?pending=true", headers=clinician).json()]

    client.post(f"/api/assessments/{new['id']}/feedback", json={"feedback": "agree"}, headers=clinician)
    pending = client.get("/api/assessments?pending=true", headers=clinician).json()
    assert new["id"] not in [a["id"] for a in pending] and all(a["feedback"] is None for a in pending)

    overview = client.get("/api/overview", headers=clinician).json()
    assert overview["assessment_counts"]["today"] >= 1 and overview["assessment_counts"]["pending_review"] == len(pending)
    assert overview["recent_assessments"][0]["id"] == new["id"]


def test_no_stage_is_recorded_and_dementia_gets_no_progression_risk(client, clinician, trained):
    """The clinician enters measurements only; the staging model estimates the stage, and a patient whose most
    likely stage is Alzheimer's dementia gets stage percentages but no progression risk."""
    patient, visit = mci_visit(client, clinician)
    new = client.post(f"/api/patients/{patient['id']}/visits", headers=clinician,
                      json={"visit_date": "2026-09-01", "values": visit["values"]})
    assert new.status_code == 201 and new.json().get("clinical_stage") is None
    severe = {**visit["values"], "mmse": 12, "cdr_sb": 12, "adas_cog13": 55, "faq": 25, "ravlt_immediate": 12,
              "hippocampus": 4500.0, "entorhinal": 2200.0}
    result = client.post(f"/api/visits/{visit['id']}/what-if", json={"values": severe}, headers=clinician).json()
    stage = result["results"]["staging"]
    assert stage["category"] == "AD" and abs(sum(stage["probabilities"].values()) - 1) < 1e-3
    assert "progression" not in result["results"]
    assert any("most likely current stage is Alzheimer's dementia" in n for n in result["notes"])


def test_what_if_does_not_store(client, clinician, trained):
    patient, visit = mci_visit(client, clinician)
    before = len(client.get(f"/api/patients/{patient['id']}", headers=clinician).json()["assessments"])
    edited = {**visit["values"], "hippocampus": 4000.0}
    response = client.post(f"/api/visits/{visit['id']}/what-if", json={"values": edited}, headers=clinician)
    assert response.status_code == 200 and response.json()["what_if"] is True
    assert len(client.get(f"/api/patients/{patient['id']}", headers=clinician).json()["assessments"]) == before


def test_too_much_missing_data_is_refused(client, clinician, trained):
    patient = client.post("/api/patients", json={"full_name": "Test Patient", "patient_code": "P-TEST-1", "sex": 0, "birth_year": 1952, "education_years": 12},
                          headers=clinician).json()
    visit = client.post(f"/api/patients/{patient['id']}/visits",
                        json={"visit_date": "2026-09-01", "clinical_stage": "MCI", "values": {"mmse": 26}}, headers=clinician).json()
    response = client.post(f"/api/visits/{visit['id']}/assessments", headers=clinician)
    assert response.status_code == 422 and "missing" in response.json()["detail"]


def test_out_of_range_values_are_rejected(client, clinician):
    patient, _ = mci_visit(client, clinician)
    response = client.post(f"/api/patients/{patient['id']}/visits",
                           json={"visit_date": "2026-09-01", "clinical_stage": "MCI", "values": {"mmse": 42}}, headers=clinician)
    assert response.status_code == 400 and "MMSE" in response.json()["detail"]


def test_no_result_without_explanation(client, clinician, trained, monkeypatch):
    """FR-10: if SHAP fails the assessment is withheld and nothing is stored."""
    from backend.services import clinical_service

    def broken(*args, **kwargs):
        raise RuntimeError("explainer unavailable")

    monkeypatch.setattr(clinical_service, "shapley_values", broken)
    patient, visit = mci_visit(client, clinician)
    before = len(client.get(f"/api/patients/{patient['id']}", headers=clinician).json()["assessments"])
    response = client.post(f"/api/visits/{visit['id']}/assessments", headers=clinician)
    assert response.status_code == 422 and "withheld" in response.json()["detail"]
    assert len(client.get(f"/api/patients/{patient['id']}", headers=clinician).json()["assessments"]) == before


def test_audit_chain_detects_tampering(client, admin, clinician):
    patient, _ = mci_visit(client, clinician)  # patient access is logged
    entries = client.get("/api/audit", params={"action": "patient_viewed"}, headers=admin).json()
    assert entries and entries[0]["actor"] == "dr.rao"
    assert client.get("/api/audit/verify", headers=admin).json()["intact"] is True

    with get_connection() as conn:
        conn.execute("UPDATE audit_log SET actor = 'someone-else' WHERE id = ?", (entries[0]["id"],))
    status = client.get("/api/audit/verify", headers=admin).json()
    assert status["intact"] is False and status["first_broken_id"] == entries[0]["id"]
    with get_connection() as conn:
        conn.execute("UPDATE audit_log SET actor = 'dr.rao' WHERE id = ?", (entries[0]["id"],))
    assert audit.verify_chain()["intact"] is True
