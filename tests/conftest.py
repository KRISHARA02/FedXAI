"""Shared fixtures for the structured-feature pipeline tests."""

import os

import pytest

# The Site Agents' background loop would write heartbeats into whichever node a test module is using;
# tests run the agents directly instead.
os.environ.setdefault("FEDXAI_AGENT_INTERVAL_S", "0")

from ml.data.cohort import SITES, generate_site_cohort


@pytest.fixture(scope="session")
def site_records():
    return {site.site_id: generate_site_cohort(site, seed=42) for site in SITES}
