"""SHAP explanations (FR-09, FR-16) and the signed model registry (FR-03)."""

import json
import os

import numpy as np
import pandas as pd
import pytest

from ml.data.cohort import MODEL_FEATURES
from ml.explainability.shapley import plain_language_summary, shapley_values
from ml.federated.federation import FederationConfig, run_federation
from ml.model_registry import IntegrityError, ModelRegistry, RegistryError, next_version
from ml.signing import FederationKeys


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


def test_plain_language_summary_is_short_and_honest_about_missing_data():
    c = lambda label, value, contribution: {"label": label, "value": value, "display_value": str(value), "contribution": contribution}
    contributions = [c("Plasma p-tau217", None, -0.097), c("Ventricular volume", 66.3, 0.074), c("Age", 85, -0.070),
                     c("Hippocampal volume", 5.4, 0.065), c("MMSE", 26, -0.0004)]
    text = plain_language_summary("MCI - elevated risk", 0.30, 0.14, contributions)
    assert "30%" in text and "above the model's decision threshold of 14%" in text
    assert "higher: Ventricular volume (66.3) and Hippocampal volume (5.4)" in text and "lower: Age (85)" in text
    assert "1 of 5 inputs were not measured (Plasma p-tau217)" in text and "not a clinical finding" in text
    assert "confidence" not in text and "Plasma p-tau217 (" not in text  # a missing input is never called a driver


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
    assert v2 == "progression-v1.1"  # a manual run between cycles is a minor version too
    if report["model_status"] == "released":
        registry.activate(v2, "admin")
        assert registry.active("progression")["version_id"] == v2
    registry.activate(v1, "admin")  # roll back
    assert registry.active("progression")["version_id"] == v1


def test_versions_are_numbered_major_minor(registry_with_model):
    # The first model of a task is 1.0; each cycle raises the minor number; the December cycle starts the next major.
    assert next_version(None, False) == (1, 0)
    assert next_version({"version": 3, "major": 1, "minor": 10}, False) == (1, 11)
    assert next_version({"version": 12, "major": 1, "minor": 11}, True) == (2, 0)
    assert next_version({"version": 13, "major": 2, "minor": 0}, False) == (2, 1)
    assert next_version({"version": 6}, False) == (6, 1)  # entries from before major.minor count as 6.0

    registry, first = registry_with_model
    entry = registry.get(first)
    assert first == "progression-v1.0" and (entry["major"], entry["minor"]) == (1, 0)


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
    # A node that trusts a different federation public key refuses the artefact.
    other_key = ModelRegistry(registry.root, keys=FederationKeys(str(tmp_path / "other-federation")))
    with pytest.raises(IntegrityError, match="federation key"):
        other_key.load(version)
    # A signature made with another key but labelled with the federation's key id fails the check itself.
    forger = FederationKeys(str(tmp_path / "forger"))
    forged = {**entry, "signature_ed25519": forger.sign(entry["sha256"].encode())}
    with pytest.raises(IntegrityError, match="signature check failed"):
        registry.verify(forged)


def test_artefact_holds_no_patient_data(registry_with_model, site_records):
    registry, version = registry_with_model
    text = open(os.path.join(registry.root, registry.get(version)["file"])).read()
    artefact = json.loads(text)
    # The reference is the consortium average: values at 0, flags at the consortium's missing rates.
    reference = np.asarray(artefact["reference_input"])
    half = len(reference) // 2
    assert set(reference[:half]) == {0.0}
    assert reference[half:] == pytest.approx(registry.load(version).preprocessor.reference_input()[half:])
    assert ((reference[half:] >= 0) & (reference[half:] <= 1)).all()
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


def test_a_measurement_nobody_has_gets_no_credit(site_records, tmp_path):
    """The SHAP reference uses the consortium's missing rates, so a never-measured test explains nothing."""
    records = {k: v.assign(plasma_ptau217=np.nan) for k, v in site_records.items()}
    registry = ModelRegistry(str(tmp_path), signing_key="test-key")
    outcome = run_federation(FederationConfig(rounds=2, dp_enabled=False), records, registry=registry,
                             compare_local_only=False)
    model = registry.load(outcome.report["model_version"])
    groups = [model.preprocessor.input_columns(f) for f in MODEL_FEATURES]
    x, _ = model.preprocessor.transform(records["hospital_a"].iloc[:3], "hospital_a")
    plasma = MODEL_FEATURES.index("plasma_ptau217")
    for row in x:
        values = shapley_values(lambda rows: model.predict(rows)[:, 1], row, model.reference, groups, num_orderings=16)
        assert values[plasma] == 0.0
