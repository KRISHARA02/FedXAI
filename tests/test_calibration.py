"""Calibration and the validation-chosen threshold (app/ml/evaluation/calibration.py)."""

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import expit, log_softmax

from ml.evaluation import calibration as calib
from ml.federated.federation import FederationConfig, run_federation
from ml.model_registry import ModelRegistry


def _fit_from_site_sums(logits_by_site, labels_by_site, task):
    cal = calib.identity(task)
    for _ in range(50):
        sums = [calib.newton_sums(z, y, cal) for z, y in zip(logits_by_site, labels_by_site)]
        cal, step = calib.newton_step(cal, sums)
        if step < 1e-10:
            break
    return cal


def test_platt_from_site_sums_equals_pooled_maximum_likelihood():
    rng = np.random.RandomState(0)
    sites = [rng.normal(size=(n, 2)) for n in (60, 40, 25)]
    labels = [(rng.rand(len(z)) < expit(1.7 * (z[:, 1] - z[:, 0]) - 0.6)).astype(int) for z in sites]
    cal = _fit_from_site_sums(sites, labels, "progression")

    s = np.concatenate([z[:, 1] - z[:, 0] for z in sites])
    y = np.concatenate(labels)

    def nll(params):
        p = np.clip(expit(params[0] * s + params[1]), 1e-12, 1 - 1e-12)
        return -np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))

    pooled = minimize(nll, [1.0, 0.0], method="BFGS").x
    assert cal["params"] == pytest.approx(pooled, abs=1e-4)


def test_temperature_from_site_sums_equals_pooled_maximum_likelihood():
    rng = np.random.RandomState(1)
    sites = [rng.normal(size=(n, 3)) * 3 for n in (80, 50)]
    labels = [np.array([rng.choice(3, p=np.exp(log_softmax(0.4 * row))) for row in z]) for z in sites]
    cal = _fit_from_site_sums(sites, labels, "staging")

    z = np.vstack(sites)
    y = np.concatenate(labels)
    pooled = minimize(lambda a: -log_softmax(a[0] * z, axis=1)[np.arange(len(y)), y].sum(), [1.0], method="BFGS").x
    assert cal["params"][0] == pytest.approx(pooled[0], abs=1e-4)
    # Temperature scaling never changes which class is most likely.
    assert np.array_equal(calib.apply(z, cal).argmax(1), z.argmax(1))


def test_identity_calibration_is_the_plain_softmax():
    z = np.array([[0.2, 1.1], [2.0, -1.0]])
    expected = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    assert calib.apply(z, calib.identity("progression")) == pytest.approx(expected)
    assert calib.apply(z, None) == pytest.approx(expected)


def test_threshold_meets_the_specificity_target_on_pooled_validation_counts():
    rng = np.random.RandomState(2)
    sites = []
    for n in (70, 45, 20):
        y = (rng.rand(n) < 0.3).astype(int)
        p = np.clip(0.25 + 0.3 * y + rng.normal(0, 0.15, n), 0, 1)
        sites.append((p, y))
    t = calib.choose_threshold([calib.threshold_counts(p, y) for p, y in sites])
    p_all = np.concatenate([p for p, _ in sites])
    y_all = np.concatenate([y for _, y in sites])
    specificity = np.mean(p_all[y_all == 0] < t)
    assert specificity >= 0.70
    # It is the lowest such grid point: one step lower misses the target.
    lower = t - 0.005
    assert np.mean(p_all[y_all == 0] < lower) < 0.70


def test_calibration_metrics():
    y = np.array([0, 0, 1, 1])
    assert calib.brier_score(y, np.array([0.0, 0.0, 1.0, 1.0])) == 0.0
    assert calib.expected_calibration_error(y, np.array([0.5, 0.5, 0.5, 0.5])) == pytest.approx(0.0)
    assert calib.expected_calibration_error(y, np.array([0.9, 0.9, 0.9, 0.9])) == pytest.approx(0.4)


def test_training_run_uses_validation_not_test_and_artefact_is_calibrated(site_records, tmp_path):
    registry = ModelRegistry(str(tmp_path), signing_key="test-key")
    outcome = run_federation(FederationConfig(rounds=2, dp_enabled=False), site_records, registry=registry,
                             compare_local_only=False)
    report = outcome.report
    for node in outcome.nodes:
        train, val, test = (set(df["subject_id"]) for df in (node.train_df, node.val_df, node.test_df))
        assert not (train & val) and not (train & test) and not (val & test)
    assert report["calibration"]["method"] == "platt"
    for key in ("recall_at_threshold", "specificity_at_threshold", "brier", "ece"):
        assert report["consortium"][key] is not None

    loaded = registry.load(report["model_version"])
    assert loaded.calibration == report["calibration"]
    x, _ = loaded.preprocessor.transform(outcome.nodes[0].test_df.head(5), outcome.nodes[0].site_id)
    expected = outcome.nodes[0]._test_scores(outcome.model, loaded.preprocessor, report["calibration"])[:5]
    assert loaded.predict(x) == pytest.approx(expected, abs=1e-5)
