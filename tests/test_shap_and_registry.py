"""SHAP explanations (FR-09, FR-16) and the signed model registry (FR-03)."""

import json
import os

import numpy as np
import pandas as pd
import pytest

from ml.explainability.shapley import shapley_values
from ml.federated.federation import FederationConfig, run_federation
from ml.model_registry import IntegrityError, ModelRegistry, RegistryError


def test_shapley_matches_closed_form_for_linear_model():
    w = np.array([0.5, -1.0, 2.0, 0.3])
    x, ref = np.array([1.0, 2.0, -1.0, 4.0]), np.zeros(4)
    groups = [[0], [1], [2, 3]]
    phi = shapley_values(lambda rows: rows @ w, x, ref, groups, num_orderings=32)
    assert phi == pytest.approx([0.5, -2.0, -2.0 + 1.2])


def test_shapley_adds_up_and_is_deterministic():
    predict = lambda rows: 1 / (1 + np.exp(-(rows[:, 0] * rows[:, 1] + rows[:, 2])))
    x, ref = np.array([1.0, 2.0, 0.5]), np.zeros(3)
    groups = [[0], [1], [2]]
    phi = shapley_values(predict, x, ref, groups)
    assert phi.sum() == pytest.approx(predict(x[None])[0] - predict(ref[None])[0], abs=1e-9)
    assert np.array_equal(phi, shapley_values(predict, x, ref, groups))


@pytest.fixture(scope="module")
def registry_with_model(site_records, tmp_path_factory):
    registry = ModelRegistry(str(tmp_path_factory.mktemp("registry")), signing_key="test-key")
    report = run_federation(FederationConfig(rounds=2), site_records, registry, compare_local_only=False).report
    return registry, report["model_version"]


def test_activation_and_rollback(registry_with_model, site_records):
    registry, v1 = registry_with_model
    registry.activate(v1, "admin")
    report = run_federation(FederationConfig(rounds=2, seed=7), site_records, registry, compare_local_only=False).report
    v2 = report["model_version"]
    if report["model_status"] == "released":
        registry.activate(v2, "admin")
        assert registry.active("progression")["version_id"] == v2
    registry.activate(v1, "admin")  # roll back
    assert registry.active("progression")["version_id"] == v1


def test_rejected_version_cannot_be_activated(registry_with_model, site_records):
    registry, _ = registry_with_model
    report = run_federation(FederationConfig(rounds=1, dp_enabled=False), site_records, registry, compare_local_only=False).report
    with pytest.raises(RegistryError, match="release gate"):
        registry.activate(report["model_version"], "admin")


def test_tampered_artefact_is_refused(registry_with_model, tmp_path):
    registry, version = registry_with_model
    entry = registry.get(version)
    path = os.path.join(registry.root, entry["file"])
    original = open(path, "rb").read()
    try:
        artefact = json.loads(original)
        artefact["decision_threshold"] = 0.01
        open(path, "w").write(json.dumps(artefact, sort_keys=True))
        with pytest.raises(IntegrityError):
            registry.load(version)
    finally:
        open(path, "wb").write(original)
    other_key = ModelRegistry(registry.root, signing_key="someone-else")
    with pytest.raises(IntegrityError, match="signature"):
        other_key.load(version)


def test_artefact_holds_no_patient_data(registry_with_model, site_records):
    registry, version = registry_with_model
    text = open(os.path.join(registry.root, registry.get(version)["file"])).read()
    artefact = json.loads(text)
    assert set(artefact["reference_input"]) == {0.0}
    for df in site_records.values():
        assert not any(sid in text for sid in df["subject_id"].iloc[:50])


def test_same_input_same_answer_at_two_nodes(registry_with_model, site_records):
    """FR-16: two nodes loading the same version give identical output for identical input."""
    registry, version = registry_with_model
    node_a, node_b = registry.load(version), ModelRegistry(registry.root, signing_key="test-key").load(version)
    record = site_records["hospital_b"].iloc[:5]
    xa, _ = node_a.preprocessor.transform(record, "hospital_b")
    xb, _ = node_b.preprocessor.transform(record.copy(), "hospital_b")
    assert np.abs(node_a.predict(xa) - node_b.predict(xb)).max() < 1e-6
