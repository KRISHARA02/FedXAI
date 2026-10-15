"""The unified network: one model for stage (CN/MCI/AD) and 12/24-month dementia risk, trained by the federation."""

import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.core.config import settings
from ml.data.cohort import SITES, generate_demo_patients, generate_site_cohort
from ml.federated.federation import FederationConfig, run_federation
from ml.model_registry import ModelRegistry


@pytest.fixture(scope="module")
def site_records():
    return {s.site_id: generate_site_cohort(s) for s in SITES}


def test_federated_unified_network_is_released_with_both_outputs(site_records, tmp_path):
    registry = ModelRegistry(str(tmp_path / "registry"))
    report = run_federation(FederationConfig(task="unified", rounds=5), site_records, registry=registry,
                            compare_local_only=False).report
    assert report["status"] == "completed" and report["model_status"] == "released"
    assert report["model_version"] == "unified-v1.0"
    consortium = report["consortium"]
    assert consortium["balanced_accuracy"] > 0.4 and consortium["risk24_roc_auc"] > 0.55  # learns both (chance = 0.5)
    assert all(s["epsilon"] <= 5 for s in report["sites"].values())  # trained with DP-SGD within budget
    assert set(report["calibration"]) == {"method", "stage", "risk12", "risk24"}

    registry.activate(report["model_version"], "test")
    model = registry.load_active("unified")
    x = np.random.default_rng(0).normal(size=(50, model.preprocessor.num_inputs)).astype(np.float32)
    stage, risk = model.predict(x), model.predict_risk(x)
    assert stage.shape == (50, 3) and np.allclose(stage.sum(1), 1)
    assert risk.shape == (50, 2) and np.all(risk[:, 1] >= risk[:, 0])  # 24-month risk never below 12-month

    # a second version is held to both questions at every hospital
    gate = run_federation(FederationConfig(task="unified", rounds=1, seed=7), site_records, registry=registry,
                          compare_local_only=False).report["gate"]
    checked = [c["check"] for c in gate["checks"]]
    for site in site_records:
        assert any(c.startswith(f"{site} balanced_accuracy") for c in checked)
        assert any(c.startswith(f"{site} risk24_pr_auc") for c in checked)


def test_one_unified_model_answers_both_questions_in_an_assessment(tmp_path_factory):
    original = settings.DATA_DIR
    settings.DATA_DIR = str(tmp_path_factory.mktemp("node"))
    from backend import main

    try:
        with TestClient(main.app) as client:
            login = lambda u: {"Authorization": "Bearer " + client.post(
                "/api/auth/login", json={"username": u, "password": settings.DEMO_PASSWORD}).json()["token"]}
            admin, clinician = login("admin"), login("dr.rao")
            run = client.post("/api/consortium/runs", json={"task": "unified", "rounds": 2}, headers=admin).json()
            deadline = time.time() + 180
            while (run := client.get(f"/api/consortium/runs/{run['run_id']}", headers=admin).json())["status"] == "running":
                assert time.time() < deadline
                time.sleep(0.5)
            assert run["model_status"] == "released", run
            assert client.post(f"/api/model-versions/{run['model_version']}/activate", headers=admin).status_code == 200

            mci = {p["patient_code"] for p in generate_demo_patients() if p["visits"][-1]["clinical_stage"] == "MCI"}
            summary = next(p for p in client.get("/api/patients", headers=clinician).json() if p["patient_code"] in mci)
            visit = client.get(f"/api/patients/{summary['id']}", headers=clinician).json()["visits"][-1]
            result = client.post(f"/api/visits/{visit['id']}/what-if", json={"values": visit["values"]},
                                 headers=clinician).json()
            staging = result["results"]["staging"]
            assert staging["model_version"] == run["model_version"] and staging["model_task"] == "unified"
            assert abs(sum(staging["probabilities"].values()) - 1) < 1e-3 and staging["contributions"]
            if staging["category"] != "AD":
                progression = result["results"]["progression"]
                assert progression["model_version"] == run["model_version"]  # the same single model
                assert 0 <= progression["risk_12m"] <= progression["risk"] <= 1
                assert progression["contributions"]  # SHAP explanation of the 24-month risk
    finally:
        settings.DATA_DIR = original
        main._rate_limit_store.clear()
