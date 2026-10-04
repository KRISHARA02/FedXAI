"""Remote training cycle: package -> site training on the site's own CSV -> hub combines and gates."""

import copy
import io
import json
import time

import pytest
from fastapi.testclient import TestClient

from backend.core.config import settings
from ml.federated.federation import FederationConfig, SiteNode, run_federation
from ml.federated.remote import check_site_records, check_update, combine, make_package, to_json, train_at_site
from ml.model_registry import ModelRegistry


@pytest.fixture(scope="module")
def hub(site_records, tmp_path_factory):
    registry = ModelRegistry(str(tmp_path_factory.mktemp("registry")), signing_key="test-key")
    first = run_federation(FederationConfig(rounds=2), site_records, registry, compare_local_only=False).report
    registry.activate(first["model_version"], "admin")
    entry = registry.active("progression")
    package = make_package("cycle-20261003-120000", entry, registry.verify(entry), FederationConfig())
    return registry, entry, package


def test_two_sites_train_and_the_hub_registers_the_next_version(hub, site_records):
    registry, entry, package = hub
    updates = [json.loads(to_json(train_at_site(package, site_records[s], f"team_{s[-1]}"))) for s in ("hospital_b", "hospital_c")]
    shapes = {k: tuple(p.shape) for k, p in registry.load(entry["version_id"]).model.named_parameters()}
    for u in updates:
        check_update(u, package["cycle_id"], entry["version_id"], shapes)
        assert set(u["payloads"]["update"]["metrics"]) == {"train_loss", "local_steps", "epsilon"}
        assert "subject_id" not in to_json(u) and "S" + "B-0001" not in to_json(u)  # no patient rows

    base = registry.load(entry["version_id"])
    hub_node = SiteNode("hospital_a", site_records["hospital_a"], "progression")
    cfg = FederationConfig(algorithm="fedavg", site_ids=["team_b", "team_c"])
    result = combine(base, updates, hub_node, cfg, registry)
    assert result["model_version"] == "progression-v1.1"
    assert [c["check"].split(" ")[0] for c in result["gate"]["checks"]] == ["this", "privacy"]
    new = registry.get(result["model_version"])
    assert new["training"]["site_ids"] == ["team_b", "team_c"] and new["training"]["remote_cycle"]
    assert registry.load(result["model_version"]).threshold == base.threshold  # calibration kept from the base


def test_wrong_or_tampered_files_are_refused(hub, site_records):
    registry, entry, package = hub
    shapes = {k: tuple(p.shape) for k, p in registry.load(entry["version_id"]).model.named_parameters()}
    update = json.loads(to_json(train_at_site(package, site_records["hospital_b"], "team_b")))
    with pytest.raises(ValueError, match="cycle"):
        check_update(update, "cycle-20990101-000000", entry["version_id"], shapes)
    leaky = copy.deepcopy(update)
    leaky["payloads"]["update"]["patient_rows"] = [[1, 2, 3]]
    with pytest.raises(ValueError, match="egress guard"):
        check_update(leaky, package["cycle_id"], entry["version_id"], shapes)
    changed = copy.deepcopy(package)
    changed["artefact"]["decision_threshold"] = 0.01
    with pytest.raises(ValueError, match="checksum"):
        train_at_site(changed, site_records["hospital_b"], "team_b")


def test_csv_problems_are_explained(site_records):
    problems, _ = check_site_records(site_records["hospital_b"].drop(columns=["icv", "converted_24m"]))
    assert "icv" in problems[0] and "converted_24m" in problems[0]
    problems, _ = check_site_records(site_records["hospital_b"].head(10))
    assert "at least 30" in problems[0]
    odd = site_records["hospital_b"].copy()
    odd["hippocampus"] = odd["hippocampus"] / 1000  # entered in cm3 by mistake
    assert any("Hippocampal" in w for w in check_site_records(odd)[1])


def test_admin_runs_a_remote_cycle_through_the_api(site_records, tmp_path_factory):
    original = settings.DATA_DIR
    settings.DATA_DIR = str(tmp_path_factory.mktemp("node"))
    from backend import main
    from backend.services.consortium_service import consortium

    try:
        with TestClient(main.app) as client:
            consortium._live.clear()
            admin = {"Authorization": "Bearer " + client.post("/api/auth/login", json={"username": "admin", "password": settings.DEMO_PASSWORD}).json()["token"]}
            clinician = {"Authorization": "Bearer " + client.post("/api/auth/login", json={"username": "dr.rao", "password": settings.DEMO_PASSWORD}).json()["token"]}
            assert client.post("/api/consortium/remote-cycles", headers=admin).status_code == 400  # no active model yet

            run = client.post("/api/consortium/runs", json={"rounds": 2}, headers=admin).json()
            deadline = time.time() + 120
            while (run := client.get(f"/api/consortium/runs/{run['run_id']}", headers=admin).json())["status"] == "running":
                assert time.time() < deadline
                time.sleep(0.5)
            client.post(f"/api/model-versions/{run['model_version']}/activate", headers=admin)

            assert client.post("/api/consortium/remote-cycles", headers=clinician).status_code == 403
            cycle = client.post("/api/consortium/remote-cycles", headers=admin).json()
            package = client.get(f"/api/consortium/remote-cycles/{cycle['cycle_id']}/package", headers=admin).json()
            for site in ("hospital_b", "hospital_c"):
                body = to_json(train_at_site(package, site_records[site], f"team_{site[-1]}")).encode()
                r = client.post(f"/api/consortium/remote-cycles/{cycle['cycle_id']}/updates", headers=admin,
                                files={"file": ("update.json", io.BytesIO(body), "application/json")})
                assert r.status_code == 200, r.text
            done = client.post(f"/api/consortium/remote-cycles/{cycle['cycle_id']}/run", headers=admin).json()
            assert done["status"] == "completed" and done["result"]["model_version"].endswith("v1.1")
            assert set(done["updates"]) == {"team_b", "team_c"}
            again = client.post(f"/api/consortium/remote-cycles/{cycle['cycle_id']}/run", headers=admin)
            assert again.status_code == 400  # a cycle runs once
    finally:
        settings.DATA_DIR = original
        main._rate_limit_store.clear()
