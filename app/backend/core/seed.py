"""First-start setup for a development node: tables, demo accounts and synthetic demo patients.

Every patient created here is synthetic. The demo accounts share one password
(FEDXAI_DEMO_PASSWORD) and exist for local development only.
"""

import json
from datetime import date, datetime, timezone

from backend.core import audit
from backend.core.config import settings
from backend.core.database import get_connection, init_db
from backend.core.sessions import create_user
from ml.data.cohort import generate_demo_patients

# Synthetic names for the synthetic demo patients (development only).
DEMO_NAMES = {
    0: ["Asha Verma", "Sunita Sharma", "Kavita Singh", "Meera Joshi", "Lata Mishra", "Savitri Devi", "Pooja Agarwal", "Rekha Nair"],
    1: ["Ramesh Gupta", "Mohan Lal", "Prakash Yadav", "Harish Chandra", "Vijay Kumar", "Anil Saxena", "Suresh Iyer", "Rajiv Malhotra"],
}


def _demo_name(patient_code: str, sex: int) -> str:
    names = DEMO_NAMES[int(sex)]
    return names[int(patient_code.split("-")[-1]) % len(names)]

# (username, full name, role, hospital). "admin" governs the federation; each hospital administrator
# runs one hospital's node. "node" means this node's own hospital (settings.NODE_SITE_ID).
DEMO_USERS = [
    ("dr.rao", "Dr. A. Rao", "CLINICIAN", "node"),
    ("admin", "Federation Administrator", "SUPER_ADMIN", None),
    ("admin.a", "Hospital A Administrator", "HOSPITAL_ADMIN", "hospital_a"),
    ("admin.b", "Hospital B Administrator", "HOSPITAL_ADMIN", "hospital_b"),
]


def _months_before(today: date, months: int) -> date:
    year, month = divmod(today.year * 12 + today.month - 1 - months, 12)
    return date(year, month + 1, min(today.day, 28))


def seed_demo_data() -> None:
    init_db()
    if settings.ENVIRONMENT != "development":
        return  # no demo accounts with a known password, no synthetic patients (SEC-07)
    with get_connection() as conn:
        existing = {r["username"] for r in conn.execute("SELECT username FROM users")}
        has_patients = conn.execute("SELECT COUNT(*) FROM patients").fetchone()[0] > 0
    missing = [u for u in DEMO_USERS if u[0] not in existing]  # older nodes get the newer demo accounts too
    for username, full_name, role, hospital in missing:
        create_user(username, full_name, role, settings.DEMO_PASSWORD,
                    settings.NODE_SITE_ID if hospital == "node" else hospital)
    if missing:
        audit.record("system", "demo_accounts_created", None, usernames=[u[0] for u in missing])
    if has_patients:
        _name_demo_patients()
        return

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    today = date.today()
    with get_connection() as conn:
        for patient in generate_demo_patients():
            cur = conn.execute(
                "INSERT INTO patients (patient_code, full_name, sex, birth_year, education_years, consent_ai, consent_training, created_at, created_by) "
                "VALUES (?, ?, ?, ?, ?, 1, 1, ?, 'seed')",
                (patient["patient_code"], _demo_name(patient["patient_code"], patient["sex"]), patient["sex"], patient["birth_year"], patient["education_years"], now),
            )
            for visit in patient["visits"]:
                values = {k: v for k, v in visit["values"].items() if k not in ("age", "sex", "education_years")}
                conn.execute(
                    "INSERT INTO visits (patient_id, visit_date, clinical_stage, values_json, created_at, created_by) VALUES (?, ?, ?, ?, ?, 'seed')",
                    (cur.lastrowid, _months_before(today, visit["months_ago"]).isoformat(), visit["clinical_stage"], json.dumps(values), now),
                )
    audit.record("system", "demo_patients_created", None, count=len(generate_demo_patients()), synthetic=True)


def _name_demo_patients() -> None:
    """Demo patients created before names existed get a synthetic one, so the screens can show a name."""
    with get_connection() as conn:
        rows = conn.execute("SELECT id, patient_code, sex FROM patients WHERE created_by = 'seed' AND full_name IS NULL").fetchall()
        for row in rows:
            conn.execute("UPDATE patients SET full_name = ? WHERE id = ?", (_demo_name(row["patient_code"], row["sex"]), row["id"]))
