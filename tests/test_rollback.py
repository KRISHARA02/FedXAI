"""Rolling back a failed model version (FR-25): manual, after a failed scheduler activation, and on load failure."""

import json
import os
import time

import pytest
from fastapi.testclient import TestClient

from backend.core.config import settings
from ml.data.cohort import MODEL_FEATURES, generate_demo_patients
from ml.data.preprocessing import FeaturePreprocessor
from ml.model_registry import ModelRegistry, RegistryError
from ml.models.tabular_mlp import TabularMLP


def _register(registry, passed=True):
    pre = FeaturePreprocessor({}, {}, {}, means={n: 0.0 for n in MODEL_FEATURES}, stds={n: 1.0 for n in MODEL_FEATURES})
    return registry.register("progression", TabularMLP(pre.num_inputs, 2), pre, 0.5, metrics={"consortium": {}, "sites": {}},
                             training={}, gate={"passed": passed})["version_id"]


def _corrupt(registry, version_id):
    with open(os.path.join(registry.root, registry.get(version_id)["file"]), "a", encoding="utf-8") as f:
        f.write(" ")


@pytest.fixture
def registry(tmp_path):
    return ModelRegistry(str(tmp_path), signing_key="test-key")


def test_rollback_restores_the_version_it_replaced(registry):
    v1, v2, v3 = (_register(registry) for _ in range(3))
    registry.activate(v1, "admin")
    registry.activate(v3, "scheduler")  # v3 replaced v1; v2 was never used
    restored = registry.rollback("progression", "admin", "wrong predictions at the memory clinic")
    assert restored["version_id"] == v1 and restored["restored_from"] == v3
    assert registry.active("progression")["version_id"] == v1
    failed = registry.get(v3)
    assert failed["withdrawn"] and not failed["active"] and failed["withdrawn_reason"] == "wrong predictions at the memory clinic"
    assert not registry.get(v2)["active"]


def test_rollback_skips_versions_that_fail_their_health_check(registry):
    v1, v2, v3 = (_register(registry) for _ in range(3))
    registry.activate(v2, "admin")
    registry.activate(v3, "admin")
    _corrupt(registry, v2)
    with pytest.raises(RegistryError):
        registry.health_check(v2)
    assert registry.rollback("progression", "admin", "failed")["version_id"] == v1


def test_rollback_with_nothing_to_restore_withdraws_the_failed_version(registry):
    v1 = _register(registry)
    _register(registry, passed=False)  # rejected versions are never restored
    registry.activate(v1, "admin")
    assert registry.rollback("progression", "system", "failed") is None
    assert registry.active("progression") is None and registry.get(v1)["withdrawn"]
    with pytest.raises(RegistryError):
        registry.rollback("progression", "system", "again")


def test_a_withdrawn_version_is_not_restored_but_can_be_reactivated(registry):
    v1, v2, v3 = (_register(registry) for _ in range(3))
    registry.activate(v1, "admin")
    registry.activate(v2, "admin")
    registry.rollback("progression", "admin", "v2 failed")
    registry.activate(v3, "admin")
    assert registry.rollback("progression", "admin", "v3 failed")["version_id"] == v1  # not the withdrawn v2
    assert registry.activate(v2, "admin")["withdrawn"] is False  # an administrator's deliberate choice


# --- through the node ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def client(tmp_path_factory):
    original = settings.DATA_DIR
    settings.DATA_DIR = str(tmp_path_factory.mktemp("node"))
    from backend import main

    with TestClient(main.app) as test_client:
        yield test_client
    settings.DATA_DIR = original
    main._rate_limit_store.clear()


def _login(client, username):
    token = client.post("/api/auth/login", json={"username": username, "password": settings.DEMO_PASSWORD}).json()["token"]
    return {"Authorization": f"Bearer {token}"}


def _train(client, admin, seed):
    run = client.post("/api/consortium/runs", json={"rounds": 2, "seed": seed}, headers=admin).json()
    deadline = time.time() + 120
    while (run := client.get(f"/api/consortium/runs/{run['run_id']}", headers=admin).json())["status"] == "running":
        assert time.time() < deadline
        time.sleep(0.5)
    assert run["model_status"] == "released", run
    return run


def _versions(client, headers):
    return {v["version_id"]: v for v in client.get("/api/model-versions", headers=headers).json()}


def test_administrator_rolls_back_and_clinician_cannot(client):
    from backend.services.consortium_service import consortium

    consortium._live.clear()
    admin, clinician = _login(client, "admin"), _login(client, "dr.rao")
    first, second = _train(client, admin, 1), _train(client, admin, 2)
    for run in (first, second):
        assert client.post(f"/api/model-versions/{run['model_version']}/activate", headers=admin).status_code == 200

    body = {"reason": "Unexpected risk scores after the update"}
    assert client.post("/api/model-versions/rollback/progression", json=body, headers=clinician).status_code == 403
    assert client.post("/api/model-versions/rollback/progression", json={"reason": ""}, headers=admin).status_code == 422
    response = client.post("/api/model-versions/rollback/progression", json=body, headers=admin)
    assert response.status_code == 200, response.text
    assert response.json()["restored"]["version_id"] == first["model_version"]
    versions = _versions(client, admin)
    assert versions[first["model_version"]]["active"] and versions[second["model_version"]]["withdrawn"]
    assert versions[second["model_version"]]["lifecycle"] == "WITHDRAWN"
    assert list(_versions(client, clinician)) == [first["model_version"]]  # clinicians see only what is in use
    # Nothing earlier than the first version: refused rather than leaving the node without a model.
    assert client.post("/api/model-versions/rollback/progression", json=body, headers=admin).status_code == 409
    log = client.get("/api/audit?limit=20", headers=admin).json()
    entry = next(e for e in log if e["action"] == "model_rolled_back")
    assert entry["target"] == second["model_version"] and entry["detail"]["restored"] == first["model_version"]


def test_scheduler_does_not_activate_a_version_that_fails_its_health_check(client, monkeypatch):
    """The scheduler's activation goes through the same validated path as an administrator's: a version
    that fails the health check is refused before it goes live, and the current version stays active."""
    from backend.services import clinical_service
    from backend.services.consortium_service import consortium

    admin = _login(client, "admin")
    before = clinical_service.registry().active("progression")["version_id"]
    new = _train(client, admin, 3)
    monkeypatch.setattr(ModelRegistry, "health_check", lambda self, version_id: (_ for _ in ()).throw(RegistryError("NaN output")))
    run = {"run_id": new["run_id"], "model_version": new["model_version"], "config": {"task": "progression"}}
    consortium._activate_latest(run)
    assert run["auto_activated"] is False and "NaN output" in run["activation_refused"]
    versions = _versions(client, admin)
    assert versions[before]["active"] and not versions[new["model_version"]]["active"]
    log = client.get("/api/audit?limit=20", headers=admin).json()
    refused = next(e for e in log if e["action"] == "model_activation_rejected")
    assert refused["target"] == new["model_version"] and refused["actor"] == "scheduler"


def test_an_active_version_that_no_longer_loads_is_rolled_back_during_an_assessment(client):
    from backend.services import clinical_service

    admin, clinician = _login(client, "admin"), _login(client, "dr.rao")
    reg = clinical_service.registry()
    good = reg.active("progression")["version_id"]
    bad = _train(client, admin, 5)["model_version"]
    assert client.post(f"/api/model-versions/{bad}/activate", headers=admin).status_code == 200
    _corrupt(reg, bad)
    clinical_service._model_cache.clear()

    mci = {p["patient_code"] for p in generate_demo_patients() if p["visits"][-1]["clinical_stage"] == "MCI"}
    summary = next(p for p in client.get("/api/patients", headers=clinician).json() if p["patient_code"] in mci)
    visit = client.get(f"/api/patients/{summary['id']}", headers=clinician).json()["visits"][-1]
    response = client.post(f"/api/visits/{visit['id']}/assessments", headers=clinician)
    assert response.status_code == 201, response.text
    assert response.json()["result"]["results"]["progression"]["model_version"] == good
    assert reg.get(bad)["withdrawn"] and reg.get(bad)["withdrawn_by"] == "agent-hospital_a"
    json.dumps(response.json())  # serialisable as stored
