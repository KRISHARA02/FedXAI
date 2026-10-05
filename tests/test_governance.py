"""Role hierarchy, hospital tenancy, Site Agent, participation, model lifecycle and scoped reports.

Super administrator ("admin") governs the federation; hospital administrators ("admin.a", "admin.b")
operate their own hospital; the clinician ("dr.rao") works at this node's hospital (hospital_a);
Site Agents authenticate with a per-hospital token.
"""

import json
import os
import sqlite3
import time

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.core.config import settings

AGENT_TOKENS = {"hospital_b": "b" * 40, "hospital_c": "c" * 40}


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    original = settings.DATA_DIR, dict(settings.AGENT_TOKENS), settings.RATE_LIMIT_PER_MINUTE
    settings.DATA_DIR = str(tmp_path_factory.mktemp("node"))
    settings.RATE_LIMIT_PER_MINUTE = 10_000  # this module polls training runs; the limit is tested elsewhere
    settings.AGENT_TOKENS.clear()
    settings.AGENT_TOKENS.update(AGENT_TOKENS)
    from backend import main
    from backend.services.consortium_service import consortium

    consortium._live.clear()
    with TestClient(main.app) as test_client:
        yield test_client
    settings.DATA_DIR, settings.RATE_LIMIT_PER_MINUTE = original[0], original[2]
    settings.AGENT_TOKENS.clear()
    settings.AGENT_TOKENS.update(original[1])
    main._rate_limit_store.clear()


def login(client, username):
    response = client.post("/api/auth/login", json={"username": username, "password": settings.DEMO_PASSWORD})
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['token']}"}


@pytest.fixture(scope="module")
def users(client):
    from backend.core.sessions import create_user

    create_user("dr.b", "Dr. B", "CLINICIAN", settings.DEMO_PASSWORD, "hospital_b")  # works at another hospital
    return {name: login(client, name) for name in ("admin", "admin.a", "admin.b", "dr.rao", "dr.b")}


def train(client, headers, seed, **body):
    response = client.post("/api/consortium/runs", json={"rounds": 2, "seed": seed, **body}, headers=headers)
    assert response.status_code == 202, response.text
    run = response.json()
    deadline = time.time() + 120
    while (run := client.get(f"/api/consortium/runs/{run['run_id']}", headers=headers).json())["status"] == "running":
        assert time.time() < deadline
        time.sleep(0.3)
    return run


def released(client, users, seed):
    run = train(client, users["admin"], seed)
    assert run["model_status"] == "released", run
    return run["model_version"]


def audit(client, users, action):
    return [e for e in client.get("/api/audit?limit=200", headers=users["admin"]).json() if e["action"] == action]


# --- authorization and tenancy -------------------------------------------------------------------

def test_sign_in_returns_role_hospital_and_permissions(client, users):
    me = client.get("/api/auth/me", headers=users["admin.b"]).json()
    assert me["role"] == "HOSPITAL_ADMIN" and me["hospital_id"] == "hospital_b"
    assert "agent:manage_self" in me["permissions"] and "model:activate" not in me["permissions"]
    assert client.get("/api/auth/me", headers=users["admin"]).json()["hospital_id"] is None


def test_super_admin_sees_every_hospital_and_hospital_admin_only_their_own(client, users):
    everyone = client.get("/api/consortium/sites", headers=users["admin"]).json()
    assert {s["site_id"] for s in everyone} == {"hospital_a", "hospital_b", "hospital_c"}
    assert all("agent" in s and "participation" in s for s in everyone)
    own = client.get("/api/consortium/sites", headers=users["admin.b"]).json()
    assert [s["site_id"] for s in own] == ["hospital_b"]
    assert client.get("/api/consortium/sites/hospital_b", headers=users["admin.b"]).status_code == 200
    assert client.get("/api/consortium/sites/hospital_a", headers=users["admin.b"]).status_code == 403
    for path, body in (("participation", {"action": "pause"}), ("automation", {"enabled": False})):
        assert client.post(f"/api/consortium/sites/hospital_a/{path}", json=body, headers=users["admin.b"]).status_code == 403
    assert client.post("/api/consortium/sites/hospital_a/agent/check", headers=users["admin.b"]).status_code == 403


def test_clinician_has_no_administrative_controls(client, users):
    clinician = users["dr.rao"]
    assert [s["site_id"] for s in client.get("/api/consortium/sites", headers=clinician).json()] == ["hospital_a"]
    assert client.post("/api/consortium/sites/hospital_a/participation", json={"action": "pause"}, headers=clinician).status_code == 403
    assert client.post("/api/consortium/sites/hospital_a/automation", json={"enabled": False}, headers=clinician).status_code == 403
    assert client.get("/api/consortium/sites/hospital_a", headers=clinician).status_code == 403
    assert client.get("/api/consortium/runs", headers=clinician).status_code == 403
    assert client.post("/api/consortium/runs", json={}, headers=clinician).status_code == 403
    assert client.get("/api/audit", headers=clinician).status_code == 403


def test_patient_records_stay_with_their_hospitals_clinicians(client, users):
    assert client.get("/api/patients", headers=users["dr.rao"]).status_code == 200
    patient_id = client.get("/api/patients", headers=users["dr.rao"]).json()[0]["id"]
    for other in ("dr.b", "admin", "admin.a"):  # another hospital's clinician, the federation, an administrator
        assert client.get("/api/patients", headers=users[other]).status_code == 403
        assert client.get(f"/api/patients/{patient_id}", headers=users[other]).status_code == 403


def test_overview_shows_patient_details_only_to_the_hospitals_clinicians(client, users):
    from backend.core.database import get_connection

    with get_connection() as conn:
        patient_id = conn.execute("SELECT id FROM patients LIMIT 1").fetchone()["id"]
        visit = conn.execute("SELECT id FROM visits WHERE patient_id = ?", (patient_id,)).fetchone()
        names = [r["full_name"] for r in conn.execute("SELECT full_name FROM patients")]
    client.get(f"/api/patients/{patient_id}", headers=users["dr.rao"])  # leaves clinical activity in the log
    for other in ("admin", "admin.a", "dr.b"):
        text = client.get("/api/overview", headers=users[other]).text
        assert not any(n and n in text for n in names), other
        assert json.loads(text)["recent_assessments"] == [] and json.loads(text)["recent_activity"] == []
    assert visit is not None


def test_hospital_admin_cannot_change_the_federation(client, users):
    hospital_admin = users["admin.a"]
    assert client.post("/api/consortium/runs", json={}, headers=hospital_admin).status_code == 403
    assert client.post("/api/consortium/sites", json={"name": "New"}, headers=hospital_admin).status_code == 403
    assert client.delete("/api/consortium/sites/hospital_c", headers=hospital_admin).status_code == 403
    assert client.put("/api/federation/policy", json={"max_epsilon": 3}, headers=hospital_admin).status_code == 403
    assert client.post("/api/model-versions/progression-v1.0/activate", headers=hospital_admin).status_code == 403
    assert client.post("/api/model-versions/progression-v1.0/revoke", json={"reason": "test"}, headers=hospital_admin).status_code == 403


# --- Site Agent ----------------------------------------------------------------------------------

def heartbeat_for(site_id, **changes):
    from ml.federated import site_agent
    from ml.data.cohort import SITE_BY_ID, generate_site_cohort

    records = generate_site_cohort(SITE_BY_ID[site_id], seed=42)
    readiness = site_agent.check_readiness(records)
    drift = site_agent.check_drift(site_agent.local_profile(records), None)
    payload = site_agent.heartbeat(site_id, readiness, drift, {"progression": None, "staging": None}, None, None, True)
    return {**payload, **changes}


def agent_headers(site_id, token=None):
    return {"Authorization": f"Bearer {token or AGENT_TOKENS[site_id]}", "X-FedXAI-Agent": site_id}


def test_heartbeat_from_an_identified_agent_is_accepted(client, users):
    response = client.post("/api/federation/heartbeat", json=heartbeat_for("hospital_b"), headers=agent_headers("hospital_b"))
    assert response.status_code == 200, response.text
    assert response.json()["participation"] in ("ACTIVE", "PAUSED") and "revoked_versions" in response.json()
    site = next(s for s in client.get("/api/consortium/sites", headers=users["admin"]).json() if s["site_id"] == "hospital_b")
    assert site["agent"]["state"] == "online" and site["agent"]["via"] == "api"


def test_agent_identity_and_scope_are_enforced(client, users):
    hb = heartbeat_for("hospital_b")
    assert client.post("/api/federation/heartbeat", json=hb, headers=agent_headers("hospital_b", token="x" * 40)).status_code == 401
    assert client.post("/api/federation/heartbeat", json=hb, headers={"X-FedXAI-Agent": "hospital_b"}).status_code == 401
    # hospital_b's agent reporting for hospital_c: refused
    other = heartbeat_for("hospital_c")
    assert client.post("/api/federation/heartbeat", json=other, headers=agent_headers("hospital_b")).status_code == 403
    # an agent token is not a user session
    assert client.get("/api/consortium/sites", headers=agent_headers("hospital_b")).status_code == 401
    assert audit(client, users, "agent_identity_rejected")


def test_heartbeat_off_the_allow_list_is_blocked(client, users):
    leaky = {**heartbeat_for("hospital_b"), "patient_name": "Jane Doe"}
    assert client.post("/api/federation/heartbeat", json=leaky, headers=agent_headers("hospital_b")).status_code == 422
    free_text = heartbeat_for("hospital_b", readiness_issues=["MMSE 12 for patient 042"])
    assert client.post("/api/federation/heartbeat", json=free_text, headers=agent_headers("hospital_b")).status_code == 422
    assert any(e["target"] == "hospital_b" for e in audit(client, users, "egress_blocked"))


def test_automation_can_be_paused_and_resumed(client, users):
    from backend.services.consortium_service import consortium

    paused = client.post("/api/consortium/sites/hospital_a/automation", json={"enabled": False, "reason": "maintenance"},
                         headers=users["admin.a"])
    assert paused.status_code == 200 and paused.json()["automation_enabled"] is False
    plan = consortium.plan_participation(["hospital_a", "hospital_b"], trigger="scheduled")
    assert plan["hospital_a"]["status"] == "automation_paused"
    assert consortium.plan_participation(["hospital_a", "hospital_b"], trigger="manual")["hospital_a"]["status"] == "participating"
    assert audit(client, users, "automation_paused")[0]["detail"]["reason"] == "maintenance"
    client.post("/api/consortium/sites/hospital_a/automation", json={"enabled": True}, headers=users["admin.a"])
    assert audit(client, users, "automation_resumed")


# --- training participation and data readiness ------------------------------------------------------

def test_skipped_and_paused_hospitals_do_not_participate(client, users):
    from backend.services.consortium_service import consortium

    skip = client.post("/api/consortium/sites/hospital_b/participation", json={"action": "skip", "reason": "EHR migration"},
                       headers=users["admin.b"])
    assert skip.status_code == 200
    run = train(client, users["admin"], 1)
    assert run["config"]["site_ids"] == ["hospital_a", "hospital_c"]
    assert run["participation"]["hospital_b"] == {"status": "skipped", "reason": "EHR migration"}
    assert consortium.hospital_state("hospital_b")["skip_next_round"] is None  # one round only
    assert audit(client, users, "training_skipped")[0]["target"] == "hospital_b"

    client.post("/api/consortium/sites/hospital_b/participation", json={"action": "pause"}, headers=users["admin.b"])
    client.post("/api/consortium/sites/hospital_c/participation", json={"action": "pause"}, headers=users["admin"])  # not theirs
    assert consortium.hospital_state("hospital_c")["participation"] == "ACTIVE"
    response = client.post("/api/consortium/runs", json={"rounds": 2}, headers=users["admin"])
    assert response.status_code == 202
    assert response.json()["participation"]["hospital_b"]["status"] == "paused"
    train_done = client.get(f"/api/consortium/runs/{response.json()['run_id']}", headers=users["admin"])
    while train_done.json()["status"] == "running":
        time.sleep(0.3)
        train_done = client.get(f"/api/consortium/runs/{response.json()['run_id']}", headers=users["admin"])
    client.post("/api/consortium/sites/hospital_b/participation", json={"action": "resume"}, headers=users["admin.b"])
    assert consortium.hospital_state("hospital_b")["participation"] == "ACTIVE"


def test_hospital_admin_sees_runs_only_through_their_own_hospital(client, users):
    runs = client.get("/api/consortium/runs", headers=users["admin.b"]).json()
    assert runs
    for run in runs:
        assert set(run["sites"]) <= {"hospital_b"} and set(run["participation"]) <= {"hospital_b"}
        assert all(s["site_id"] == "hospital_b" for r in run["rounds"] for s in r["sites"])


def test_invalid_local_data_blocks_training_at_that_hospital(client, users):
    path = os.path.join(settings.DATA_DIR, "sites", "hospital_c", "records.csv")
    original = pd.read_csv(path)
    broken = original.copy()
    broken.loc[broken.index[:3], "mmse"] = 99  # impossible MMSE scores
    broken.to_csv(path, index=False)
    try:
        run = train(client, users["admin"], 1)
        assert "hospital_c" not in run["config"]["site_ids"]
        assert run["participation"]["hospital_c"]["status"] == "blocked"
        assert "value_ranges" in run["participation"]["hospital_c"]["reason"]
        assert audit(client, users, "training_blocked")[0]["target"] == "hospital_c"
    finally:
        original.to_csv(path, index=False)


def test_unexpected_record_count_change_needs_confirmation(client, users):
    from backend.services.consortium_service import consortium

    consortium._update_state("hospital_b", record_baseline=100)  # as if the hospital had 100 records when it last trained
    detail = client.post("/api/consortium/sites/hospital_b/agent/check", headers=users["admin.b"]).json()
    assert detail["readiness"]["status"] == "blocked" and "record_count" in detail["readiness"]["issues"]
    confirmed = client.post("/api/consortium/sites/hospital_b/readiness/confirm-records", headers=users["admin.b"])
    assert confirmed.status_code == 200 and confirmed.json()["readiness"]["status"] in ("ready", "warning")
    assert audit(client, users, "readiness_record_count_confirmed")


def test_too_few_participating_hospitals_refuses_the_run(client, users):
    from backend.services.consortium_service import consortium

    consortium._update_state("hospital_b", participation="PAUSED")
    consortium._update_state("hospital_c", participation="PAUSED")
    try:
        response = client.post("/api/consortium/runs", json={"rounds": 2}, headers=users["admin"])
        assert response.status_code == 409 and "at least two" in response.json()["detail"]
    finally:
        consortium._update_state("hospital_b", participation="ACTIVE")
        consortium._update_state("hospital_c", participation="ACTIVE")


# --- policy -------------------------------------------------------------------------------------

def test_policy_can_only_tighten_platform_limits(client, users):
    admin = users["admin"]
    assert client.put("/api/federation/policy", json={"max_epsilon": 6}, headers=admin).status_code == 400
    assert client.put("/api/federation/policy", json={"gate_tolerance": 0.5}, headers=admin).status_code == 400
    tightened = client.put("/api/federation/policy", json={"max_epsilon": 4.9}, headers=admin)
    assert tightened.status_code == 200 and tightened.json()["max_epsilon"] == 4.9
    run = train(client, admin, 1)
    assert any("epsilon <= 4.9" in c["check"] for c in run["gate"]["checks"])
    client.put("/api/federation/policy", json={"max_epsilon": 5.0}, headers=admin)
    assert audit(client, users, "federation_policy_changed")


# --- model lifecycle ------------------------------------------------------------------------------

def test_versions_are_signed_with_the_federation_key(client, users):
    from backend.services import clinical_service

    version = released(client, users, 1)
    entry = next(v for v in client.get("/api/model-versions", headers=users["admin"]).json() if v["version_id"] == version)
    assert entry["signature_status"] == "verified" and entry["key_id"] and "signature" not in entry
    pem = client.get("/api/federation/public-key").text
    assert pem.startswith("-----BEGIN PUBLIC KEY-----") and "PRIVATE" not in pem
    keys = clinical_service.registry().keys
    assert keys.verify(entry["sha256"].encode(), entry["signature_ed25519"])


def test_release_gate_is_required_before_activation(client, users):
    from backend.services import clinical_service

    reg = clinical_service.registry()
    version = released(client, users, 1)
    with open(os.path.join(reg.root, "index.json")) as f:
        index = json.load(f)
    for e in index:
        if e["version_id"] == version:
            e["status"] = "rejected"
    with open(os.path.join(reg.root, "index.json"), "w") as f:
        json.dump(index, f)
    response = client.post(f"/api/model-versions/{version}/activate", headers=users["admin"])
    assert response.status_code == 409 and "release gate" in response.json()["detail"]
    assert audit(client, users, "model_activation_rejected")[0]["target"] == version


def test_artefact_with_an_invalid_signature_is_refused(client, users):
    from backend.services import clinical_service

    reg = clinical_service.registry()
    version = released(client, users, 1)
    with open(os.path.join(reg.root, reg.get(version)["file"]), "a", encoding="utf-8") as f:
        f.write(" ")
    response = client.post(f"/api/model-versions/{version}/activate", headers=users["admin"])
    assert response.status_code == 409
    checks = client.get(f"/api/model-versions/{version}/activation-checks", headers=users["admin"]).json()
    assert next(c for c in checks if c["check"] == "signature")["passed"] is False


def test_revoked_version_is_replaced_and_can_never_be_activated(client, users):
    from backend.services import clinical_service

    admin = users["admin"]
    first, second = released(client, users, 1), released(client, users, 2)
    for v in (first, second):
        assert client.post(f"/api/model-versions/{v}/activate", headers=admin).status_code == 200, v
    revoked = client.post(f"/api/model-versions/{second}/revoke", json={"reason": "Unsafe calibration"}, headers=admin)
    assert revoked.status_code == 200, revoked.text
    assert revoked.json()["restored"]["version_id"] == first
    response = client.post(f"/api/model-versions/{second}/activate", headers=admin)
    assert response.status_code == 409 and "revoked" in response.json()["detail"].lower()
    listing = {v["version_id"]: v for v in client.get("/api/model-versions", headers=admin).json()}
    assert listing[second]["lifecycle"] == "REVOKED" and listing[first]["lifecycle"] == "ACTIVE"
    revocations = client.get("/api/federation/revocations", headers=users["admin.b"]).json()
    assert any(r["version_id"] == second and r["signature_valid"] for r in revocations)
    with pytest.raises(Exception):
        clinical_service.registry().load(second)
    events = audit(client, users, "model_revoked")
    assert events[0]["target"] == second and events[0]["detail"]["restored"] == first
    rollback = audit(client, users, "model_rolled_back")[0]
    assert rollback["detail"]["old_version"] == second and rollback["detail"]["restored"] == first
    assert rollback["detail"]["reason"].startswith("Revoked")


def test_a_forged_revocation_is_not_trusted(client, users):
    from backend.services import clinical_service

    reg = clinical_service.registry()
    path = os.path.join(reg.root, "revocations.json")
    records = json.load(open(path)) if os.path.exists(path) else []
    target = reg.active("progression")["version_id"]
    forged = records + [{**(records[0] if records else {"sha256": "0" * 64, "key_id": "x", "signature": "00" * 64}),
                         "version_id": target, "reason": "forged by a hospital", "issued_by": "admin.b",
                         "revoked_at": "2026-01-01T00:00:00+00:00"}]
    json.dump(forged, open(path, "w"))
    try:
        assert not reg.is_revoked(target)
        assert any(r["version_id"] == target and not r["signature_valid"] for r in reg.revocations())
    finally:
        json.dump(records, open(path, "w"))


# --- which hospitals a round covers -------------------------------------------------------------

def test_a_paused_hospital_is_still_checked_by_the_release_gate(client, users):
    from backend.services import clinical_service
    from backend.services.consortium_service import consortium

    active = clinical_service.registry().active("progression")["version_id"]
    consortium._update_state("hospital_b", participation="PAUSED")
    try:
        run = train(client, users["admin"], 3)
    finally:
        consortium._update_state("hospital_b", participation="ACTIVE")
    assert run["config"]["site_ids"] == ["hospital_a", "hospital_c"]
    check = next(c for c in run["gate"]["checks"] if c["check"].startswith("hospital_b"))
    assert check["check"].endswith(f"vs {active} (did not train)")
    assert "hospital_b" in run["gate"]["evaluated_sites"]
    # Its result is part of the gate decision, and shows in its own administrator's validation view.
    assert run["gate"]["passed"] == all(c["passed"] for c in run["gate"]["checks"])
    own = next(v for v in client.get("/api/model-versions", headers=users["admin.b"]).json()
               if v["version_id"] == run["model_version"])
    assert set(own["hospital_validation"]) == {"hospital_b"}


def test_a_version_never_checked_at_this_hospital_is_not_activated(client, users):
    from backend.services import lifecycle_service

    entry = {"version_id": "progression-v9.0", "status": "released", "file": "missing.json", "sha256": "0" * 64,
             "metrics": {"sites": {"hospital_b": {"epsilon": 1.0}, "hospital_c": {"epsilon": 1.0}}},
             "gate": {"evaluated_sites": ["hospital_b", "hospital_c"]}}
    coverage = next(c for c in lifecycle_service.activation_checks(entry) if c["check"] == "hospital_coverage")
    assert not coverage["passed"] and settings.NODE_SITE_ID in coverage["detail"]
    entry["gate"]["evaluated_sites"].append(settings.NODE_SITE_ID)  # sat the round out but was evaluated
    coverage = next(c for c in lifecycle_service.activation_checks(entry) if c["check"] == "hospital_coverage")
    assert coverage["passed"]


def test_scheduler_does_not_activate_while_this_hospitals_automation_is_paused(client, users):
    from backend.services import clinical_service
    from backend.services.consortium_service import consortium

    reg = clinical_service.registry()
    before = reg.active("progression")
    version = next(e["version_id"] for e in reg.list_versions("progression")
                   if e["status"] == "released" and not e["active"] and not reg.is_revoked(e["version_id"]))
    consortium._update_state(settings.NODE_SITE_ID, automation_enabled=False)
    try:
        run = {"run_id": "run-test", "model_version": version}
        consortium._activate_latest(run)
    finally:
        consortium._update_state(settings.NODE_SITE_ID, automation_enabled=True)
    assert run["auto_activated"] is False and "Automation is paused" in run["activation_refused"]
    assert clinical_service.registry().active("progression")["version_id"] == before["version_id"]


def test_a_refused_start_keeps_the_hospitals_skip(client, users):
    from backend.services.consortium_service import consortium

    client.post("/api/consortium/sites/hospital_b/participation", json={"action": "skip", "reason": "Audit week"},
                headers=users["admin.b"])
    consortium._update_state("hospital_c", participation="PAUSED")
    try:
        response = client.post("/api/consortium/runs", json={"rounds": 2}, headers=users["admin"])
        assert response.status_code == 409  # only hospital_a is left
        assert consortium.hospital_state("hospital_b")["skip_next_round"]["reason"] == "Audit week"
    finally:
        consortium._update_state("hospital_c", participation="ACTIVE")
    run = train(client, users["admin"], 5)  # the next round that runs is the one hospital_b skips
    assert "hospital_b" not in run["config"]["site_ids"]
    assert consortium.hospital_state("hospital_b")["skip_next_round"] is None


def test_policy_never_loosens_a_stricter_run(client, users):
    from backend.services.consortium_service import consortium
    from ml.federated.federation import FederationConfig

    run = consortium.start(FederationConfig(rounds=2, seed=6, max_epsilon=4.0, gate_tolerance=0.005),
                           {"username": "admin", "role": "SUPER_ADMIN"})
    consortium.wait_idle()
    assert run["config"]["max_epsilon"] == 4.0 and run["config"]["gate_tolerance"] == 0.005
    assert any("epsilon <= 4.0" in c["check"] for c in run["gate"]["checks"])


def test_a_finished_run_is_complete_when_it_says_so(client, users):
    from backend.services.consortium_service import consortium

    response = client.post("/api/consortium/runs", json={"rounds": 2, "seed": 8}, headers=users["admin"])
    run_id = response.json()["run_id"]
    while (run := consortium.get_run(run_id))["status"] == "running":
        time.sleep(0.01)
    # Saved, timestamped and its hospitals' baselines written at the moment it stops being "running".
    assert run["finished_at"] and os.path.exists(os.path.join(consortium.runs_dir, f"{run_id}.json"))
    assert consortium.hospital_state("hospital_a")["last_training"] == run["started_at"]


def test_model_views_are_scoped(client, users):
    hospital = client.get("/api/model-versions", headers=users["admin.b"]).json()
    assert hospital and all(set(v["metrics"]["sites"]) <= {"hospital_b"} for v in hospital)
    assert all(set(v["hospital_validation"]) <= {"hospital_b"} for v in hospital)
    assert all(not c["check"].startswith(("hospital_a", "hospital_c")) for v in hospital for c in v["gate"]["checks"])
    clinician = client.get("/api/model-versions", headers=users["dr.rao"]).json()
    assert clinician and all(v["active"] and v["metrics"]["sites"] == {} for v in clinician)


# --- reports and audit ------------------------------------------------------------------------

def test_report_scopes(client, users):
    assert client.get("/api/reports/global", headers=users["admin"]).status_code == 200
    for other in ("admin.a", "dr.rao"):
        assert client.get("/api/reports/global", headers=users[other]).status_code == 403
    assert client.get("/api/reports/site", headers=users["admin"]).status_code == 403
    assert client.get("/api/reports/site", headers=users["dr.rao"]).status_code == 403
    assert client.get("/api/reports/clinical", headers=users["admin.a"]).status_code == 403

    site = client.get("/api/reports/site", headers=users["admin.b"]).json()
    assert site["hospital"]["site_id"] == "hospital_b"
    assert all(set(r["participation"]) == {"hospital_b"} for r in site["training"])
    assert all(e["actor"] in ("admin.b", "agent-hospital_b", "dr.b") or e["target"] == "hospital_b"
               or e["detail"].get("hospital_id") == "hospital_b" for e in site["audit"])

    clinical = client.get("/api/reports/clinical", headers=users["dr.rao"]).json()
    assert clinical["limitations"] and "sites" not in json.dumps(clinical)


def test_global_report_holds_no_patient_data(client, users):
    from backend.core.database import get_connection

    text = client.get("/api/reports/global", headers=users["admin"]).text
    with get_connection() as conn:
        rows = conn.execute("SELECT patient_code, full_name FROM patients").fetchall()
    assert rows and not any(r["patient_code"] in text or (r["full_name"] and r["full_name"] in text) for r in rows)
    report = json.loads(text)
    assert {h["site_id"] for h in report["hospitals"]} == {"hospital_a", "hospital_b", "hospital_c"}
    assert report["audit_summary"]["chain"]["intact"]


def test_hospital_admin_audit_is_limited_to_their_hospital(client, users):
    entries = client.get("/api/audit?limit=500", headers=users["admin.b"]).json()
    assert entries
    assert all(e["actor"] in ("admin.b", "dr.b", "agent-hospital_b") or e["target"] == "hospital_b"
               or e["detail"].get("hospital_id") == "hospital_b" for e in entries)
    assert client.get("/api/audit/verify", headers=users["admin.b"]).status_code == 403


def test_audit_entries_carry_a_request_id(client, users):
    response = client.post("/api/consortium/sites/hospital_b/participation", json={"action": "participate"},
                           headers=users["admin.b"])
    rid = response.headers["X-Request-ID"]
    entry = audit(client, users, "training_participation_participate")[0]
    assert entry["detail"]["request_id"] == rid and entry["detail"]["role"] == "HOSPITAL_ADMIN"


# --- migration of older databases ---------------------------------------------------------------

def test_old_role_schema_is_migrated(tmp_path):
    from backend.core import database

    original = settings.DATA_DIR
    settings.DATA_DIR = str(tmp_path)
    try:
        conn = sqlite3.connect(database.database_path())
        conn.executescript("""
            CREATE TABLE users (id INTEGER PRIMARY KEY, username TEXT UNIQUE NOT NULL, full_name TEXT NOT NULL,
                role TEXT NOT NULL CHECK (role IN ('CLINICIAN', 'ADMIN')), password_hash TEXT NOT NULL,
                active INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL);
            INSERT INTO users VALUES (1, 'admin', 'Site Administrator', 'ADMIN', 'x', 1, '2026-01-01');
            INSERT INTO users VALUES (2, 'dr.rao', 'Dr. A. Rao', 'CLINICIAN', 'x', 1, '2026-01-01');
        """)
        conn.close()
        database.init_db()
        database.init_db()  # idempotent
        with database.get_connection() as conn:
            rows = {r["username"]: dict(r) for r in conn.execute("SELECT * FROM users")}
        assert rows["admin"]["role"] == "SUPER_ADMIN" and rows["admin"]["hospital_id"] is None
        assert rows["dr.rao"]["role"] == "CLINICIAN" and rows["dr.rao"]["hospital_id"] == settings.NODE_SITE_ID
    finally:
        settings.DATA_DIR = original
