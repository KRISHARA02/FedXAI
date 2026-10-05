"""Shared fixtures for the structured-feature pipeline tests."""

import os

import pytest

# The Site Agents' background loop would write heartbeats into whichever node a test module is using;
# tests run the agents directly instead.
os.environ.setdefault("FEDXAI_AGENT_INTERVAL_S", "0")

import sys

from ml.data.cohort import SITES, generate_site_cohort


@pytest.fixture(autouse=True)
def _finish_training_runs():
    """Let every training run a test started finish before the test (and its module's data directory)
    is torn down. A run that outlives its test would write its results, baselines and audit entries
    into whatever data directory is configured next, such as the real node's ./data."""
    yield
    service = sys.modules.get("backend.services.consortium_service")
    if service is not None:
        service.consortium.wait_idle()


@pytest.fixture(scope="session")
def site_records():
    return {site.site_id: generate_site_cohort(site, seed=42) for site in SITES}
