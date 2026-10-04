"""Create a sign-in account on this clinical node.

Usage:
    python -m scripts.create_user dr.mehta "Dr. R. Mehta" CLINICIAN --hospital hospital_a
    python -m scripts.create_user it.desk "IT Desk" HOSPITAL_ADMIN --hospital hospital_a
    python -m scripts.create_user gov "Federation governance" SUPER_ADMIN

The password is asked for interactively and stored as a PBKDF2 hash.
"""

import argparse
import getpass
import sqlite3

from backend.core import audit
from backend.core.database import init_db
from backend.core.sessions import create_user


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a FedXAI node account")
    parser.add_argument("username")
    parser.add_argument("full_name")
    parser.add_argument("role", choices=["CLINICIAN", "HOSPITAL_ADMIN", "SUPER_ADMIN"])
    parser.add_argument("--hospital", help="hospital id (e.g. hospital_a); required except for SUPER_ADMIN")
    args = parser.parse_args()
    if (args.role == "SUPER_ADMIN") != (args.hospital is None):
        raise SystemExit("Give --hospital for clinicians and hospital administrators, and not for a super administrator.")

    password = getpass.getpass("Password (min. 10 characters): ")
    if len(password) < 10 or password != getpass.getpass("Repeat password: "):
        raise SystemExit("Passwords do not match or are shorter than 10 characters.")
    init_db()
    try:
        create_user(args.username, args.full_name, args.role, password, args.hospital)
    except sqlite3.IntegrityError:
        raise SystemExit(f"User '{args.username}' already exists.")
    audit.record("cli", "account_created", args.username, role=args.role, hospital_id=args.hospital)
    print(f"Created {args.role.lower()} account '{args.username}'.")


if __name__ == "__main__":
    main()
