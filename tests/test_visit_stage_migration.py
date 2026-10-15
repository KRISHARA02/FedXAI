import sqlite3

from backend.core.database import _migrate_visit_stage


def test_old_visits_table_loses_the_required_stage_but_keeps_its_rows():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript("""
        CREATE TABLE patients (id INTEGER PRIMARY KEY);
        CREATE TABLE visits (id INTEGER PRIMARY KEY, patient_id INTEGER NOT NULL REFERENCES patients(id),
            visit_date TEXT NOT NULL, clinical_stage TEXT NOT NULL CHECK (clinical_stage IN ('CN', 'MCI', 'AD')),
            values_json TEXT NOT NULL, created_at TEXT NOT NULL, created_by TEXT NOT NULL, updated_at TEXT);
        INSERT INTO patients VALUES (1);
        INSERT INTO visits VALUES (7, 1, '2026-01-01', 'MCI', '{}', 'now', 'dr', NULL);
    """)
    _migrate_visit_stage(conn)
    _migrate_visit_stage(conn)  # idempotent
    assert dict(conn.execute("SELECT id, clinical_stage FROM visits").fetchone()) == {"id": 7, "clinical_stage": "MCI"}
    conn.execute("INSERT INTO visits (patient_id, visit_date, values_json, created_at, created_by) "
                 "VALUES (1, '2026-09-01', '{}', 'now', 'dr')")  # no stage needed any more
    assert conn.execute("SELECT COUNT(*) FROM visits WHERE clinical_stage IS NULL").fetchone()[0] == 1
