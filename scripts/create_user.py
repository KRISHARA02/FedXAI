"""Create a sign-in account on this clinical node.

Usage:
    python -m scripts.create_user dr.mehta "Dr. R. Mehta" CLINICIAN
    python -m scripts.create_user it.desk "IT Desk" ADMIN

The password is asked for interactively and stored as a PBKDF2 hash.
"""

import argparse
import getpass
import sqlite3

from backend.app.core import audit
from backend.app.core.database import init_db
from backend.app.core.sessions import create_user


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a FedXAI node account")
    parser.add_argument("username")
    parser.add_argument("full_name")
    parser.add_argument("role", choices=["CLINICIAN", "ADMIN"])
    args = parser.parse_args()

    password = getpass.getpass("Password (min. 10 characters): ")
    if len(password) < 10 or password != getpass.getpass("Repeat password: "):
        raise SystemExit("Passwords do not match or are shorter than 10 characters.")
    init_db()
    try:
        create_user(args.username, args.full_name, args.role, password)
    except sqlite3.IntegrityError:
        raise SystemExit(f"User '{args.username}' already exists.")
    audit.record("cli", "account_created", args.username, role=args.role)
    print(f"Created {args.role.lower()} account '{args.username}'.")


if __name__ == "__main__":
    main()
