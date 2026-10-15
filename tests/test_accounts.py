"""Accounts: hospital administrators give their clinicians access; the super administrator adds and removes
administrators and clinicians at any hospital and sees every hospital's accounts; passwords are never readable."""

import pytest
from fastapi.testclient import TestClient

from backend.core.config import settings

PASSWORD = "Clinic-pass-2026"


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    original = settings.DATA_DIR
    settings.DATA_DIR = str(tmp_path_factory.mktemp("node"))
    from backend import main
    with TestClient(main.app) as test_client:
        yield test_client
    settings.DATA_DIR = original
    main._rate_limit_store.clear()


def login(client, username, password=settings.DEMO_PASSWORD):
    response = client.post("/api/auth/login", json={"username": username, "password": password})
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['token']}"}


def test_accounts_per_hospital(client):
    admin, admin_a, admin_b = (login(client, u) for u in ("admin", "admin.a", "admin.b"))
    clinician = {"email": "Dr.Mehta@HospitalA.org", "full_name": "Dr. Mehta", "password": PASSWORD}

    # A hospital administrator adds a clinician to their own hospital, never an administrator.
    created = client.post("/api/users", json=clinician, headers=admin_a)
    assert created.status_code == 201, created.text
    assert created.json()["hospital_id"] == "hospital_a" and created.json()["created_by"] == "admin.a"
    assert "password" not in str(created.json()).lower().replace("password_reset", "")
    assert client.post("/api/users", json={**clinician, "email": "x@a.org", "role": "HOSPITAL_ADMIN"}, headers=admin_a).status_code == 403
    assert client.post("/api/users", json=clinician, headers=admin_a).status_code == 409
    assert client.post("/api/users", json={**clinician, "email": "nope"}, headers=admin_a).status_code == 400

    # The clinician signs in with the email (any case) and the password the administrator set.
    dr = login(client, "dr.mehta@hospitala.org", PASSWORD)
    assert client.get("/api/users", headers=dr).status_code == 403

    # Hospital B's administrator neither sees nor changes hospital A's accounts.
    account_id = created.json()["id"]
    assert all(a["hospital_id"] == "hospital_b" for a in client.get("/api/users", headers=admin_b).json()["accounts"])
    assert client.patch(f"/api/users/{account_id}", json={"active": False}, headers=admin_b).status_code == 404

    # The super administrator adds a hospital administrator and sees accounts hospital-wise.
    assert client.post("/api/users", json={**clinician, "email": "dr@c.org"}, headers=admin).status_code == 400  # needs a hospital
    assert client.post("/api/users", json={**clinician, "email": "dr@c.org", "hospital_id": "hospital_c"}, headers=admin).status_code == 201
    new_admin = client.post("/api/users", json={"email": "admin@hospital-c.org", "full_name": "Hospital C Admin",
                                                 "password": PASSWORD, "role": "HOSPITAL_ADMIN", "hospital_id": "hospital_c"},
                            headers=admin)
    assert new_admin.status_code == 201, new_admin.text
    listing = client.get("/api/users", headers=admin).json()
    assert {"hospital_a", "hospital_b", "hospital_c"} <= set(listing["hospitals"])
    by_email = {a["email"]: a for a in listing["accounts"]}
    assert by_email["dr.mehta@hospitala.org"]["hospital_id"] == "hospital_a"
    assert by_email["dr.mehta@hospitala.org"]["last_sign_in"] is not None
    assert "admin" not in by_email  # the super administrator is not a hospital account
    assert client.patch(f"/api/users/{new_admin.json()['id']}", json={"active": False}, headers=admin).json()["active"] is False
    assert client.patch(f"/api/users/{by_email['admin.a']['id']}", json={"active": False}, headers=admin_a).status_code == 404  # not yourself

    # Disabling ends the clinician's session; a new password works once re-enabled.
    assert client.patch(f"/api/users/{account_id}", json={"active": False}, headers=admin_a).json()["active"] is False
    assert client.get("/api/auth/me", headers=dr).status_code == 401
    client.patch(f"/api/users/{account_id}", json={"active": True, "password": "Another-pass-99"}, headers=admin_a)
    login(client, "dr.mehta@hospitala.org", "Another-pass-99")
