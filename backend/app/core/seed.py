"""First-start setup for a development node: tables, demo accounts and synthetic demo patients.

Every patient created here is synthetic. The demo accounts share one password
(FEDXAI_DEMO_PASSWORD) and exist for local development only.
"""

import json
from datetime import date, datetime, timezone

from backend.app.core import audit
from backend.app.core.config import settings
from backend.app.core.database import get_connection, init_db
from backend.app.core.sessions import create_user
from ml.data.cohort import generate_demo_patients

DEMO_USERS = [
    ("dr.rao", "Dr. A. Rao", "CLINICIAN"),
    ("admin", "Site Administrator", "ADMIN"),
]


def _months_before(today: date, months: int) -> date:
    year, month = divmod(today.year * 12 + today.month - 1 - months, 12)
    return date(year, month + 1, min(today.day, 28))


def seed_demo_data() -> None:
    init_db()
    with get_connection() as conn:
        has_users = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0] > 0
        has_patients = conn.execute("SELECT COUNT(*) FROM patients").fetchone()[0] > 0
    if not has_users:
        for username, full_name, role in DEMO_USERS:
            create_user(username, full_name, role, settings.DEMO_PASSWORD)
        audit.record("system", "demo_accounts_created", None, usernames=[u[0] for u in DEMO_USERS])
    if has_patients:
        return

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    today = date.today()
    with get_connection() as conn:
        for patient in generate_demo_patients():
            cur = conn.execute(
                "INSERT INTO patients (patient_code, sex, birth_year, education_years, consent_ai, consent_training, created_at, created_by) "
                "VALUES (?, ?, ?, ?, 1, 1, ?, 'seed')",
                (patient["patient_code"], patient["sex"], patient["birth_year"], patient["education_years"], now),
            )
            for visit in patient["visits"]:
                values = {k: v for k, v in visit["values"].items() if k not in ("age", "sex", "education_years")}
                conn.execute(
                    "INSERT INTO visits (patient_id, visit_date, clinical_stage, values_json, created_at, created_by) VALUES (?, ?, ?, ?, ?, 'seed')",
                    (cur.lastrowid, _months_before(today, visit["months_ago"]).isoformat(), visit["clinical_stage"], json.dumps(values), now),
                )
    audit.record("system", "demo_patients_created", None, count=len(generate_demo_patients()), synthetic=True)
