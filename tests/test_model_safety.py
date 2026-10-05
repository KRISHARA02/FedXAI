"""Safeguards around which model version is released and used.

- The release gate also checks member hospitals that sat a round out, on their held-out patients.
- A version is never activated at a hospital where it was not trained or evaluated.
- Heartbeats accept every version id the registry has issued (v3 and v3.1).
- A lost federation key is reported, not silently replaced; revocations survive a key change.
"""

import os
import shutil

import pytest

from ml.federated.egress import check_payload
from ml.federated.federation import FederationConfig, run_federation
from ml.federated.site_agent import heartbeat
from ml.model_registry import KeyUnavailableError, ModelRegistry


def _registry(root):
    return ModelRegistry(str(root / "registry"))


@pytest.fixture(scope="module")
def with_active(site_records, tmp_path_factory):
    """A registry whose progression-v1.0 (trained at all three hospitals) is active."""
    root = tmp_path_factory.mktemp("node")
    registry = _registry(root)
    report = run_federation(FederationConfig(rounds=2), site_records, registry, compare_local_only=False).report
    registry.activate(report["model_version"], "admin")
    return root, registry, report["model_version"]


# --- release gate: hospitals that did not train -----------------------------------------------

def test_gate_checks_a_hospital_that_sat_the_round_out(with_active, site_records):
    _, registry, active = with_active
    cfg = FederationConfig(rounds=2, seed=5, site_ids=["hospital_a", "hospital_c"])
    report = run_federation(cfg, {k: site_records[k] for k in cfg.site_ids}, registry, compare_local_only=False,
                            evaluation_records={"hospital_b": site_records["hospital_b"]}).report
    gate = report["gate"]
    left_out = [c for c in gate["checks"] if c["check"].startswith("hospital_b")]
    assert len(left_out) == 1 and left_out[0]["check"].endswith(f"vs {active} (did not train)")
    assert " vs " in left_out[0]["detail"]  # both versions were scored on hospital_b's test patients
    assert gate["evaluated_sites"] == ["hospital_a", "hospital_c", "hospital_b"]
    assert "hospital_b" not in report["sites"]  # it did not train, so it has no training metrics
    assert gate["passed"] == all(c["passed"] for c in gate["checks"])


def test_gate_fails_when_a_member_hospital_cannot_be_evaluated(with_active, site_records):
    _, registry, _ = with_active
    cfg = FederationConfig(rounds=2, seed=5, site_ids=["hospital_a", "hospital_c"])
    report = run_federation(cfg, {k: site_records[k] for k in cfg.site_ids}, registry, compare_local_only=False,
                            not_evaluated={"hospital_b": "records.csv could not be read"}).report
    check = next(c for c in report["gate"]["checks"] if c["check"].startswith("hospital_b"))
    assert not check["passed"] and "could not be evaluated" in check["detail"]
    assert not report["gate"]["passed"] and report["model_status"] == "rejected"


def test_full_rounds_are_unchanged(site_records, tmp_path):
    """With every hospital training, the extra arguments change nothing: same model, same gate."""
    reports = [run_federation(FederationConfig(rounds=2, seed=9), site_records, None, compare_local_only=False,
                              **extra).report for extra in ({}, {"evaluation_records": {}, "not_evaluated": {}})]
    assert reports[0]["sites"] == reports[1]["sites"]
    assert reports[0]["gate"]["checks"] == reports[1]["gate"]["checks"]


# --- heartbeat --------------------------------------------------------------------------------

@pytest.mark.parametrize("version", ["progression-v3", "progression-v3.1"])
def test_heartbeat_accepts_every_registry_version_id(version):
    readiness = {"status": "ready", "issues": []}
    drift = {"status": "ok", "signals": []}
    payload = heartbeat("hospital_a", readiness, drift, {"progression": version, "staging": "staging-v2"},
                        None, None, True)
    check_payload(payload)


# --- federation keys --------------------------------------------------------------------------

def _key_dir(root):
    return root / "federation" / "keys"


def test_a_lost_key_is_reported_not_replaced(site_records, tmp_path):
    registry = _registry(tmp_path)
    version = run_federation(FederationConfig(rounds=1), site_records, registry, compare_local_only=False).report["model_version"]
    registry.activate(version, "admin")
    shutil.rmtree(_key_dir(tmp_path))  # e.g. the registry was copied without its keys

    reopened = _registry(tmp_path)
    assert not os.path.exists(_key_dir(tmp_path))  # no new key pair that would orphan every signed model
    with pytest.raises(KeyUnavailableError, match="restore the federation key files"):
        reopened.load(version)
    assert reopened.signature_status(reopened.get(version)) == "key_unavailable"


def test_a_different_key_is_reported_as_a_key_problem(site_records, tmp_path):
    registry = _registry(tmp_path)
    version = run_federation(FederationConfig(rounds=1), site_records, registry, compare_local_only=False).report["model_version"]
    shutil.rmtree(_key_dir(tmp_path))
    _registry(tmp_path / "elsewhere")  # makes a different key pair...
    shutil.copytree(_key_dir(tmp_path / "elsewhere"), _key_dir(tmp_path))  # ...which ends up in this node's place
    with pytest.raises(KeyUnavailableError, match="signed with federation key"):
        _registry(tmp_path).load(version)


def test_a_revoked_version_stays_revoked_after_the_key_changes(site_records, tmp_path):
    registry = _registry(tmp_path)
    run_federation(FederationConfig(rounds=1), site_records, registry, compare_local_only=False)
    registry.revoke("progression-v1.0", "admin", "Found to be miscalibrated")
    shutil.rmtree(_key_dir(tmp_path))

    reopened = _registry(tmp_path)
    assert not reopened.revocations()[0]["signature_valid"]  # the signature can no longer be checked...
    assert reopened.is_revoked("progression-v1.0")  # ...but the registry's own record still counts
    assert "progression-v1.0" in reopened.revoked_ids()
