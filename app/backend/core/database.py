"""SQLite storage for one hospital node: accounts, patients, visits, assessments, audit log.

The PRD names PostgreSQL; SQLite keeps the prototype to one file with no server
to run. The schema is plain SQL, so moving to PostgreSQL later is mechanical.
"""

import os
import sqlite3
import threading
from contextlib import contextmanager
from typing import Iterator

from backend.core.config import settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY,
    username TEXT UNIQUE NOT NULL,
    full_name TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('SUPER_ADMIN', 'HOSPITAL_ADMIN', 'CLINICIAN')),
    password_hash TEXT NOT NULL,
    active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    hospital_id TEXT
);
CREATE TABLE IF NOT EXISTS sessions (
    token_hash TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id),
    expires_at TEXT NOT NULL,
    created_at TEXT,
    last_seen_at TEXT,
    ended_at TEXT
);
CREATE TABLE IF NOT EXISTS patients (
    id INTEGER PRIMARY KEY,
    patient_code TEXT UNIQUE NOT NULL,
    full_name TEXT,
    sex INTEGER NOT NULL,
    birth_year INTEGER NOT NULL,
    education_years REAL NOT NULL,
    consent_ai INTEGER NOT NULL DEFAULT 1,
    consent_training INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    created_by TEXT NOT NULL,
    hospital_ref TEXT  -- the patient's id in the hospital's FHIR system, when added from it
);
CREATE TABLE IF NOT EXISTS visits (
    id INTEGER PRIMARY KEY,
    patient_id INTEGER NOT NULL REFERENCES patients(id),
    visit_date TEXT NOT NULL,
    clinical_stage TEXT CHECK (clinical_stage IN ('CN', 'MCI', 'AD')),  -- legacy: doctor-recorded stage, no longer asked
    values_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    created_by TEXT NOT NULL,
    updated_at TEXT,
    vitals_json TEXT,       -- vitals from the hospital (not model inputs)
    provenance_json TEXT    -- per measurement: hospital source and date
);
CREATE TABLE IF NOT EXISTS assessments (
    id INTEGER PRIMARY KEY,
    visit_id INTEGER NOT NULL REFERENCES visits(id),
    patient_id INTEGER NOT NULL REFERENCES patients(id),
    created_at TEXT NOT NULL,
    created_by TEXT NOT NULL,
    inputs_json TEXT NOT NULL,
    result_json TEXT NOT NULL,
    feedback TEXT CHECK (feedback IN ('agree', 'uncertain', 'disagree')),
    feedback_note TEXT,
    feedback_by TEXT,
    feedback_at TEXT
);
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY,
    ts TEXT NOT NULL,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    target TEXT,
    detail_json TEXT NOT NULL,
    prev_hash TEXT NOT NULL,
    hash TEXT NOT NULL
);
"""

_lock = threading.Lock()


def database_path() -> str:
    return os.path.join(settings.DATA_DIR, "fedxai_node.db")


@contextmanager
def get_connection() -> Iterator[sqlite3.Connection]:
    """One connection per call; writes are serialised with a process-wide lock."""
    os.makedirs(settings.DATA_DIR, exist_ok=True)
    with _lock:
        conn = sqlite3.connect(database_path())
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()


def init_db() -> None:
    with get_connection() as conn:
        conn.executescript(SCHEMA)
        # Databases created before sign-in tracking lack these session columns.
        have = {row["name"] for row in conn.execute("PRAGMA table_info(sessions)")}
        for column in ("created_at", "last_seen_at", "ended_at"):
            if column not in have:
                conn.execute(f"ALTER TABLE sessions ADD COLUMN {column} TEXT")
        # Patient names were added later; they stay in this node's database and are never part of training data.
        if "full_name" not in {row["name"] for row in conn.execute("PRAGMA table_info(patients)")}:
            conn.execute("ALTER TABLE patients ADD COLUMN full_name TEXT")
        _migrate_roles(conn)
        _migrate_visit_stage(conn)
        # hospital data columns, added after the tables they extend
        if "hospital_ref" not in {row["name"] for row in conn.execute("PRAGMA table_info(patients)")}:
            conn.execute("ALTER TABLE patients ADD COLUMN hospital_ref TEXT")
        visit_columns = {row["name"] for row in conn.execute("PRAGMA table_info(visits)")}
        if "vitals_json" not in visit_columns:
            conn.execute("ALTER TABLE visits ADD COLUMN vitals_json TEXT")
        if "provenance_json" not in visit_columns:
            conn.execute("ALTER TABLE visits ADD COLUMN provenance_json TEXT")
        # who gave an account its access (a hospital or super administrator); NULL for seeded accounts
        if "created_by" not in {row["name"] for row in conn.execute("PRAGMA table_info(users)")}:
            conn.execute("ALTER TABLE users ADD COLUMN created_by TEXT")


def _migrate_visit_stage(conn: sqlite3.Connection) -> None:
    """Visits used to require a doctor-recorded stage (CN/MCI/AD); the model now estimates the stage itself.

    SQLite cannot drop NOT NULL in place, so the table is copied with ids and recorded stages kept.
    """
    sql = conn.execute("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'visits'").fetchone()["sql"]
    if "clinical_stage TEXT NOT NULL" not in sql:
        return
    conn.commit()
    conn.execute("PRAGMA foreign_keys = OFF")
    conn.executescript("""
        BEGIN;
        CREATE TABLE visits_new (
            id INTEGER PRIMARY KEY,
            patient_id INTEGER NOT NULL REFERENCES patients(id),
            visit_date TEXT NOT NULL,
            clinical_stage TEXT CHECK (clinical_stage IN ('CN', 'MCI', 'AD')),
            values_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            created_by TEXT NOT NULL,
            updated_at TEXT
        );
        INSERT INTO visits_new SELECT id, patient_id, visit_date, clinical_stage, values_json, created_at, created_by,
                                      updated_at FROM visits;
        DROP TABLE visits;
        ALTER TABLE visits_new RENAME TO visits;
        COMMIT;
    """)
    conn.execute("PRAGMA foreign_keys = ON")


def _migrate_roles(conn: sqlite3.Connection) -> None:
    """Databases from before the role hierarchy allow only CLINICIAN and ADMIN and have no hospital.

    The old ADMIN ran federated training, managed hospitals and activated models for the whole
    consortium, which is the SUPER_ADMIN role now; clinicians belong to this node's hospital. SQLite
    cannot change a CHECK constraint in place, so the table is copied (ids kept, sessions stay valid).
    """
    sql = conn.execute("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'users'").fetchone()["sql"]
    if "SUPER_ADMIN" in sql:
        return
    conn.commit()
    conn.execute("PRAGMA foreign_keys = OFF")
    conn.executescript(f"""
        BEGIN;
        CREATE TABLE users_new (
            id INTEGER PRIMARY KEY,
            username TEXT UNIQUE NOT NULL,
            full_name TEXT NOT NULL,
            role TEXT NOT NULL CHECK (role IN ('SUPER_ADMIN', 'HOSPITAL_ADMIN', 'CLINICIAN')),
            password_hash TEXT NOT NULL,
            active INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL,
            hospital_id TEXT
        );
        INSERT INTO users_new (id, username, full_name, role, password_hash, active, created_at, hospital_id)
            SELECT id, username,
                   CASE WHEN role = 'ADMIN' AND full_name = 'Site Administrator' THEN 'Federation Administrator' ELSE full_name END,
                   CASE WHEN role = 'ADMIN' THEN 'SUPER_ADMIN' ELSE role END,
                   password_hash, active, created_at,
                   CASE WHEN role = 'ADMIN' THEN NULL ELSE '{settings.NODE_SITE_ID}' END
            FROM users;
        DROP TABLE users;
        ALTER TABLE users_new RENAME TO users;
        COMMIT;
    """)
    conn.execute("PRAGMA foreign_keys = ON")
