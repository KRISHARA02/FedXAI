"""Aggregation (FR-01, FR-02), DP-SGD accounting (FR-18) and the release gate (FR-25)."""

import copy

import numpy as np
import pytest
import torch

import torch.nn.functional as F

from ml.federated.federation import (
    FederationConfig, SiteNode, _train_rounds, aggregate, fit_preprocessor, per_sample_gradients, run_federation,
)
from ml.federated.privacy import dp_sgd_epsilon
from ml.model_registry import ModelRegistry
from ml.models.tabular_mlp import TabularMLP


def _nodes(site_records, task="progression"):
    nodes = [SiteNode(s, df, task) for s, df in site_records.items()]
    pre = fit_preprocessor(nodes)
    for node in nodes:
        node.prepare(pre)
    return nodes, pre


def test_scaffold_equals_fedavg_in_round_one(site_records):
    """With zero control variates, SCAFFOLD's first round is exactly FedAvg."""
    nodes, pre = _nodes(site_records)
    results = {}
    for algorithm in ("fedavg", "scaffold"):
        cfg = FederationConfig(algorithm=algorithm, rounds=1, dp_enabled=False)
        model, _ = _train_rounds(nodes, cfg, pre, record=False)
        results[algorithm] = model.state_dict()
    for name in results["fedavg"]:
        assert torch.allclose(results["fedavg"][name], results["scaffold"][name], atol=1e-6)

    cfg = FederationConfig(algorithm="scaffold", rounds=2, dp_enabled=False)
    model2, _ = _train_rounds(nodes, cfg, pre, record=False)
    cfg.algorithm = "fedavg"
    model2_avg, _ = _train_rounds(nodes, cfg, pre, record=False)
    assert any(not torch.allclose(a, b) for a, b in zip(model2.state_dict().values(), model2_avg.state_dict().values()))


def test_fedavg_weights_updates_by_sample_count():
    model = TabularMLP(4, 2, hidden=(3,))
    before = copy.deepcopy(model.state_dict())
    shapes = {k: p.shape for k, p in model.named_parameters()}
    updates = [
        {"num_samples": 30, "delta_weights": {k: np.ones(s) for k, s in shapes.items()}},
        {"num_samples": 10, "delta_weights": {k: -np.ones(s) for k, s in shapes.items()}},
    ]
    aggregate(model, updates, None, "fedavg", 2)
    for name, p in model.named_parameters():
        assert torch.allclose(p, before[name] + 0.5)  # 0.75 * 1 + 0.25 * -1


def test_sites_only_send_deltas_counts_and_metrics(site_records):
    nodes, pre = _nodes(site_records)
    model = TabularMLP(pre.num_inputs, 2)
    control = {k: torch.zeros_like(p) for k, p in model.named_parameters()}
    payload = nodes[0].train_round(model, control, FederationConfig(), 1, seed=1)
    assert set(payload) == {"kind", "site_id", "round", "num_samples", "delta_weights", "delta_control", "metrics"}
    assert payload["num_samples"] == len(nodes[0].train_df)


def test_per_sample_gradients_match_one_backward_pass_per_patient():
    """DP-SGD clips each patient's own gradient; the vectorised version must give exactly those gradients."""
    torch.manual_seed(0)
    model = TabularMLP(10, 3).eval()  # dropout off, so both paths see the same network
    x, y, w = torch.randn(8, 10), torch.randint(0, 3, (8,)), torch.rand(8) + 0.5
    grads, losses = per_sample_gradients(model, x, y, w)
    names, params = zip(*model.named_parameters())
    for i in range(8):
        loss = F.cross_entropy(model(x[i:i + 1]), y[i:i + 1]) * w[i]
        for name, expected in zip(names, torch.autograd.grad(loss, params)):
            assert torch.allclose(grads[name][i], expected, atol=1e-6)
        assert losses[i].item() == pytest.approx(loss.item(), abs=1e-6)


def test_epsilon_accountant_behaves():
    base = dp_sgd_epsilon(0.1, 1.5, 100)
    assert dp_sgd_epsilon(0.1, 3.0, 100) < base < dp_sgd_epsilon(0.1, 1.5, 400)
    assert dp_sgd_epsilon(0.1, 0.0, 100) == float("inf")
    assert 5.0 < dp_sgd_epsilon(0.01, 1.1, 10_000) < 7.5  # in line with published DP-SGD figures


def test_release_gate(site_records, tmp_path):
    registry = ModelRegistry(str(tmp_path / "registry"), signing_key="test")
    no_dp = run_federation(FederationConfig(rounds=2, dp_enabled=False), site_records, registry, compare_local_only=False).report
    assert not no_dp["gate"]["passed"] and no_dp["model_status"] == "rejected"

    first = run_federation(FederationConfig(rounds=3), site_records, registry, compare_local_only=False).report
    assert first["gate"]["passed"], first["gate"]
    assert all(site["epsilon"] <= 5 for site in first["sites"].values())
    registry.activate(first["model_version"], "admin")

    # A one-round model is compared against the active one, site by site.
    weak = run_federation(FederationConfig(rounds=1, learning_rate=0.001), site_records, registry, compare_local_only=False).report
    compared = [c for c in weak["gate"]["checks"] if "vs progression-v" in c["check"]]
    assert len(compared) == 3
    assert weak["gate"]["compared_with"] == first["model_version"]
