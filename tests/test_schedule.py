"""Monthly retraining (FR-24): an overdue task is retrained with its last settings and the new
version becomes active if it passes the release gate. Also checks the admin overview feed."""

import json
import os
import time
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from backend.core.config import settings


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    original = settings.DATA_DIR
    settings.DATA_DIR = str(tmp_path_factory.mktemp("node"))
    from backend import main

    with TestClient(main.app) as test_client:
        yield test_client
    settings.DATA_DIR = original
    main._rate_limit_store.clear()


def wait(client, headers, run_id):
    deadline = time.time() + 120
    while (run := client.get(f"/api/consortium/runs/{run_id}", headers=headers).json())["status"] == "running":
        assert time.time() < deadline
        time.sleep(0.5)
    return run


def test_overdue_task_is_retrained_and_activated(client):
    from backend.services.consortium_service import consortium

    consortium._live.clear()  # the service is process-wide; forget runs other test modules left in memory
    token = client.post("/api/auth/login", json={"username": "admin", "password": settings.DEMO_PASSWORD}).json()["token"]
    admin = {"Authorization": f"Bearer {token}"}

    assert consortium.run_due() is None  # nothing trained yet, so nothing is due
    first = wait(client, admin, client.post("/api/consortium/runs", json={"rounds": 2, "task": "unified"}, headers=admin).json()["run_id"])
    assert first["trigger"] == "manual" and first["model_status"] == "released"
    assert consortium.run_due() is None  # trained just now: not due

    # Pretend the run happened a month ago.
    path = os.path.join(consortium.runs_dir, f"{first['run_id']}.json")
    first["started_at"] = (datetime.now(timezone.utc) - timedelta(days=settings.RETRAIN_DAYS + 1)).isoformat(timespec="seconds")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(first, f)
    consortium._live.pop(first["run_id"])  # as after a restart: the file is the record

    second = wait(client, admin, consortium.run_due()["run_id"])
    assert second["status"] == "completed", second.get("error")
    assert second["trigger"] == "scheduled" and second["started_by"] == "scheduler"
    assert second["config"]["rounds"] == 2  # same settings as the last run
    assert second["model_status"] == "released" and second["auto_activated"]
    versions = {v["version_id"]: v for v in client.get("/api/model-versions", headers=admin).json()}
    assert versions[second["model_version"]]["active"] and versions[second["model_version"]]["activated_by"] == "scheduler"
    assert not versions[first["model_version"]]["active"]

    overview = client.get("/api/overview", headers=admin).json()
    assert [r["run_id"] for r in overview["recent_runs"][:2]] == [second["run_id"], first["run_id"]]
    assert overview["recent_runs"][0]["sites"][0]["location"]
    # the monthly cycle trains the single network that replaced the progression and staging models
    assert [s["task"] for s in overview["schedule"]] == ["unified"]
    assert overview["schedule"][0]["last_run"] == second["run_id"] and overview["schedule"][0]["next_due_at"]
    assert second["config"]["task"] == "unified"


def test_cycle_falls_on_the_30th():
    from backend.services.consortium_service import next_cycle

    utc = timezone.utc
    assert next_cycle(datetime(2026, 10, 3, 9, tzinfo=utc)) == datetime(2026, 10, 30, tzinfo=utc)
    assert next_cycle(datetime(2026, 10, 30, 0, tzinfo=utc)) == datetime(2026, 11, 30, tzinfo=utc)  # strictly after
    assert next_cycle(datetime(2026, 12, 31, tzinfo=utc)) == datetime(2027, 1, 30, tzinfo=utc)
    assert next_cycle(datetime(2027, 2, 1, tzinfo=utc)) == datetime(2027, 2, 28, tzinfo=utc)  # short month


def test_only_the_december_cycle_is_a_major_release():
    from backend.services.consortium_service import is_major_cycle

    assert is_major_cycle("2026-12-30T00:00:00+00:00")
    assert not is_major_cycle("2027-01-30T00:00:00+00:00") and not is_major_cycle("2026-11-30T00:00:00+00:00")
    assert not is_major_cycle(None)  # a manual run


def test_admin_adds_removes_and_restores_hospitals(client):
    from backend.services.consortium_service import consortium

    token = client.post("/api/auth/login", json={"username": "admin", "password": settings.DEMO_PASSWORD}).json()["token"]
    admin = {"Authorization": f"Bearer {token}"}
    ids = lambda: [s["site_id"] for s in client.get("/api/consortium/sites", headers=admin).json()]

    added = client.post("/api/consortium/sites", json={"name": "Hospital D - Test", "location": "Noida", "num_patients": 150},
                        headers=admin).json()
    assert added["site_id"] in ids()
    assert client.delete(f"/api/consortium/sites/{settings.NODE_SITE_ID}", headers=admin).status_code == 409  # own node
    assert client.delete(f"/api/consortium/sites/{added['site_id']}", headers=admin).status_code == 204
    assert added["site_id"] not in ids()
    assert [r["site_id"] for r in client.get("/api/consortium/sites/removed", headers=admin).json()] == [added["site_id"]]
    assert client.post(f"/api/consortium/sites/{added['site_id']}/restore", headers=admin).status_code == 204
    assert added["site_id"] in ids()

    # The next cycle uses the current members and falls on a 30th (last day in February).
    for item in consortium.schedule():
        due = datetime.fromisoformat(item["next_due_at"])
        assert due.day == 30 or due.month == 2


def test_admin_overview_shows_sign_ins_and_hospitals(client):
    def login(username):
        return {"Authorization": "Bearer " + client.post("/api/auth/login", json={"username": username, "password": settings.DEMO_PASSWORD}).json()["token"]}

    clinician = login("dr.rao")
    assert "sessions" not in client.get("/api/overview", headers=clinician).json()  # admin only
    patient_id = client.get("/api/patients", headers=clinician).json()[0]["id"]
    client.get(f"/api/patients/{patient_id}", headers=clinician)  # recorded as patient_viewed
    client.post("/api/auth/logout", headers=clinician)
    assert client.get("/api/overview", headers=clinician).status_code == 401  # a signed-out token stays dead

    overview = client.get("/api/overview", headers=login("admin")).json()
    latest = {}
    for s in overview["sessions"]:  # newest first
        latest.setdefault(s["username"], s)
    assert latest["admin"]["state"] == "online" and latest["dr.rao"]["state"] == "signed out"
    # What each user did is listed under that sign-in; sign-in and sign-out themselves are not repeated.
    assert [a["action"] for a in latest["dr.rao"]["actions"]] == ["patient_viewed"]
    assert latest["dr.rao"]["actions"][0]["target"] == f"patient:{patient_id}"
    node = next(h for h in overview["hospitals"] if h["is_this_node"])
    assert node["signed_in_now"] >= 1 and node["time_signed_in_s"] >= 0
    assert all(h["signed_in_now"] is None for h in overview["hospitals"] if not h["is_this_node"])
