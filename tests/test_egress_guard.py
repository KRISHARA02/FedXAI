"""Egress allow-list (FR-17) and the "nothing leaks" canary check (PRD section 8)."""

import json

import numpy as np
import pytest

from ml.federated.egress import EgressViolation, check_payload
from ml.federated.federation import FederationConfig, SiteNode, run_federation

SHAPES = {"w": (2, 3), "b": (2,)}


def update(**overrides):
    payload = {
        "kind": "model_update", "site_id": "hospital_a", "round": 1, "num_samples": 10,
        "delta_weights": {"w": np.zeros((2, 3)), "b": np.zeros(2)}, "delta_control": None,
        "metrics": {"train_loss": 0.5},
    }
    payload.update(overrides)
    return payload


def test_valid_update_passes():
    check_payload(update(), SHAPES)


@pytest.mark.parametrize("bad", [
    {"patient_rows": [[71, 1, 24]]},
    {"metrics": {"train_loss": 0.5, "note": "P-1001 looked unusual"}},
    {"metrics": {"subject_id": 3.0}},
    {"delta_weights": {"w": np.zeros((2, 4)), "b": np.zeros(2)}},
    {"delta_weights": {"w": np.zeros((2, 3)), "b": np.zeros(2), "extra": np.zeros(1)}},
    {"delta_weights": {"w": np.full((2, 3), np.nan), "b": np.zeros(2)}},
    {"delta_weights": {"w": np.array([["a", "b", "c"], ["d", "e", "f"]]), "b": np.zeros(2)}},
    {"site_id": "Hospital A; DROP TABLE"},
    {"kind": "anything"},
])
def test_guard_rejects_anything_not_on_the_allow_list(bad):
    with pytest.raises(EgressViolation):
        check_payload(update(**bad), SHAPES)


def test_node_blocks_and_counts_a_leaking_payload(site_records):
    node = SiteNode("hospital_c", site_records["hospital_c"], "progression")
    row = node.train_df.iloc[0].to_dict()
    with pytest.raises(EgressViolation):
        node.send({"kind": "evaluation", "site_id": "hospital_c", "round": 1, "metrics": {}, "group_counts": {"row": row}})
    assert node.blocked == 1
    assert node.outbox == []


def test_canary_no_record_leaves_a_site_during_training(site_records):
    records = {k: v.copy() for k, v in site_records.items()}
    for site_id, df in records.items():
        df["subject_id"] = [f"CANARY-{site_id}-{i:05d}" for i in range(len(df))]
    outcome = run_federation(FederationConfig(rounds=2), records, compare_local_only=False)

    traffic = "\n".join(message for node in outcome.nodes for message in node.outbox)
    assert "CANARY" not in traffic
    for message in (json.loads(m) for node in outcome.nodes for m in node.outbox):
        assert message["kind"] in ("model_update", "evaluation", "harmonisation_sums")
    # Distinctive raw measurements must not appear either.
    hippocampus = records["hospital_c"]["hippocampus"].dropna().iloc[:20]
    assert not any(f"{v:.6f}" in traffic for v in hippocampus)
