"""Clinical node API: sign-in, roles, assessment workflow and audit log (FR-08 to FR-13, FR-19, NFR-01)."""

import time

import pytest
from fastapi.testclient import TestClient

from backend.app.core import audit
from backend.app.core.config import settings
from backend.app.core.database import get_connection


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    original = settings.DATA_DIR
    settings.DATA_DIR = str(tmp_path_factory.mktemp("node"))
    from backend.app import main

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
    patients = client.get("/api/patients", headers=headers).json()
    patient = client.get(f"/api/patients/{patients[0]['id']}", headers=headers).json()
    return patient, next(v for v in reversed(patient["visits"]) if v["clinical_stage"] == "MCI")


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
    assert result["summary"].startswith("MCI - ")

    assessment_id = response.json()["id"]
    fb = client.post(f"/api/assessments/{assessment_id}/feedback", json={"feedback": "uncertain", "note": "repeat CSF"}, headers=clinician)
    assert fb.json()["feedback"] == "uncertain"
    report = client.get(f"/api/assessments/{assessment_id}/report", headers=clinician)
    assert report.status_code == 200 and "attachment" in report.headers["content-disposition"]
    for text in (patient["patient_code"], result["model_version"], "Research prototype", "uncertain"):
        assert text in report.text


def test_what_if_does_not_store(client, clinician, trained):
    patient, visit = mci_visit(client, clinician)
    before = len(client.get(f"/api/patients/{patient['id']}", headers=clinician).json()["assessments"])
    edited = {**visit["values"], "hippocampus": 4000.0}
    response = client.post(f"/api/visits/{visit['id']}/what-if", json={"values": edited}, headers=clinician)
    assert response.status_code == 200 and response.json()["what_if"] is True
    assert len(client.get(f"/api/patients/{patient['id']}", headers=clinician).json()["assessments"]) == before


def test_too_much_missing_data_is_refused(client, clinician, trained):
    patient = client.post("/api/patients", json={"patient_code": "P-TEST-1", "sex": 0, "birth_year": 1952, "education_years": 12},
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
    from backend.app.services import clinical_service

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
