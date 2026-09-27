"""Shared fixtures for the structured-feature pipeline tests."""

import pytest

from ml.data.cohort import SITES, generate_site_cohort


@pytest.fixture(scope="session")
def site_records():
    return {site.site_id: generate_site_cohort(site, seed=42) for site in SITES}
