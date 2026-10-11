"""FedXAI-Adaptive (docs/algorithms/FedXAI_Adaptive.md): FedProx + SCAFFOLD + adaptive mu."""

import numpy as np
import torch

from ml.federated.adaptive import AdaptiveController, ControllerConfig, heterogeneity, js
from ml.federated.federation import FederationConfig, SiteNode, _train_rounds, fit_preprocessor, run_federation


def _nodes(site_records):
    nodes = [SiteNode(s, df, "progression") for s, df in site_records.items()]
    pre = fit_preprocessor(nodes)
    for node in nodes:
        node.prepare(pre)
    return nodes, pre


def _weights(nodes, pre, **cfg):
    model, history = _train_rounds(nodes, FederationConfig(dp_enabled=False, rounds=2, **cfg), pre)
    return model.state_dict(), history


def test_fedprox_scaffold_reduces_to_its_parts(site_records):
    """mu = 0 -> SCAFFOLD exactly; no control variates in round 1 -> FedProx exactly."""
    nodes, pre = _nodes(site_records)
    combo, _ = _weights(nodes, pre, algorithm="fedprox_scaffold", fedprox_mu=0.0)
    scaffold, _ = _weights(nodes, pre, algorithm="scaffold")
    assert all(torch.allclose(combo[k], scaffold[k], atol=1e-6) for k in combo)
    one = lambda algo: _train_rounds(nodes, FederationConfig(dp_enabled=False, rounds=1, algorithm=algo), pre, record=False)[0].state_dict()  # noqa: E731
    a, b = one("fedprox_scaffold"), one("fedprox")
    assert all(torch.allclose(a[k], b[k], atol=1e-6) for k in a)


def test_adaptive_is_reproducible_and_mu_stays_clamped(site_records):
    nodes, pre = _nodes(site_records)
    w1, h1 = _weights(nodes, pre, algorithm="adaptive", mu_min=0.002, mu_max=0.05)
    w2, h2 = _weights(nodes, pre, algorithm="adaptive", mu_min=0.002, mu_max=0.05)
    assert all(torch.equal(w1[k], w2[k]) for k in w1)  # same seed, same model
    sig = [s["signals"] for r in h1 for s in r["sites"]]
    assert sig[0]["mu_used"] == 0.002  # round 1: mu_min
    assert all(0.002 <= s["mu_next"] <= 0.05 for s in sig)
    assert all(r["global_val_loss"] > 0 and r["communication_bytes"]["upload"] > 0 for r in h1)


def test_controller_maps_heterogeneity_to_mu():
    ids = ["same", "odd"]
    ctl = AdaptiveController(ControllerConfig(lam=1.0), ids, {"same": 0.0, "odd": 0.5})
    base = np.ones(10)
    info = ctl.update([{"site_id": "same", "num_samples": 100, "delta_weights": {"w": base}},
                       {"site_id": "odd", "num_samples": 10, "delta_weights": {"w": -base}}])
    assert info["odd"]["mu_next"] > info["same"]["mu_next"]
    assert info["same"]["direction"] < 0.01 and info["odd"]["direction"] > 1.9


def test_smoothing_damps_a_noisy_round():
    ctl = AdaptiveController(ControllerConfig(lam=0.3, alpha=1, beta=0, gamma=0), ["x", "y"])
    calm = [{"site_id": s, "num_samples": 1, "delta_weights": {"w": np.ones(4)}} for s in ("x", "y")]
    ctl.update(calm)
    spike = [{"site_id": "x", "num_samples": 1, "delta_weights": {"w": 100 * np.ones(4)}},
             {"site_id": "y", "num_samples": 1, "delta_weights": {"w": np.ones(4)}}]
    q = ctl.update(spike)["x"]
    assert abs(q["q_bar"] - 0.3 * q["q"]) < 1e-4  # previous Qbar was 0


def test_heterogeneity_is_zero_for_identical_sites_and_grows_with_shift():
    m = lambda mean: {"f": {"n": 100.0, "sum": 100 * mean, "sum_sq": 100 * (1 + mean ** 2)}}  # noqa: E731
    assert max(heterogeneity({"a": m(0), "b": m(0)}).values()) < 1e-9
    assert heterogeneity({"a": m(0), "b": m(2)})["b"] > heterogeneity({"a": m(0), "b": m(0.5)})["b"]
    assert abs(js([1, 1], [1, 1])) < 1e-12


def test_adaptive_run_passes_egress_and_gate(site_records):
    out = run_federation(FederationConfig(algorithm="adaptive", rounds=2), site_records, compare_local_only=False)
    assert out.report["status"] == "completed"
    assert all(e["blocked"] == 0 for e in out.report["egress"].values())
    assert any(c["check"].startswith("privacy budget") for c in out.report["gate"]["checks"])
