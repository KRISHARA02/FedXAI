"""The security register stays honest (docs/security/REGISTER.md, scripts/security_check.py)."""

import os

from scripts import security_check


def test_no_sql_is_built_from_strings():
    """SEC-00: every query passes values as parameters, so SQL injection stays impossible."""
    assert security_check.sql_built_from_strings() == []


def test_register_matches_the_code():
    """An issue marked Fixed must be gone from the code, and one gone from the code must not stay Open."""
    problems = [(sec_id, problem) for sec_id, _, _, problem in security_check.check() if problem]
    assert problems == []


def test_detector_catches_sql_built_from_strings(tmp_path, monkeypatch):
    bad = tmp_path / "app" / "bad.py"
    bad.parent.mkdir()
    bad.write_text('conn.execute(f"SELECT * FROM patients WHERE code = \'{code}\'")\n', encoding="utf-8")
    monkeypatch.setattr(security_check, "ROOT", str(tmp_path))
    assert security_check.sql_built_from_strings() == [os.path.join("app", "bad.py") + ":1"]
