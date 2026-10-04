"""Re-check the security register against the code: python -m scripts.security_check

For every issue in docs/security/REGISTER.md that can be detected by reading the code, report
whether the code still has it, and flag where the register's status disagrees (marked Fixed but
still present, or Open but no longer found). Exit code 1 when the register is out of date.
"""

import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REGISTER = os.path.join(ROOT, "docs", "security", "REGISTER.md")


def _read(rel: str) -> str:
    path = os.path.join(ROOT, rel)
    return open(path, encoding="utf-8").read() if os.path.exists(path) else ""


# id -> (file, regex, how to read it): "present" = the issue exists while the regex matches;
# "missing" = the issue exists while the regex (the guard that fixes it) is NOT found.
DETECTORS = {
    "SEC-01": ("app/backend/core/config.py", r'os\.getenv\("REQUIRE_AUTH",\s*"false"\)', "present"),
    "SEC-02": ("app/backend/services/explainability_service.py", r"torch\.load\(.*weights_only=False", "present"),
    "SEC-03": ("app/backend/core/security.py", r'startswith\("token_hosp_"\)|startswith\("fedxai_"\)', "present"),
    "SEC-04": ("app/backend/core/config.py", r"fedxai_demo_key_2026|token_hosp_a_89f1", "present"),
    "SEC-05": ("app/backend/api/routes/auth.py", r'"demo_code"|Role\.ADMIN if "admin" in', "present"),
    "SEC-06": ("app/ml/model_registry.py", r"FEDXAI_SIGNING_KEY must be set outside development", "missing"),
    "SEC-07": ("app/backend/core/seed.py", r'settings\.ENVIRONMENT != "development"', "missing"),
    "SEC-09": ("app/frontend/src/services/api.ts", r"Bearer \$\{token\}", "present"),
    "SEC-16": ("app/ml/explainability/multimodal_explainer.py", r"torch\.load\(.*weights_only=False", "present"),
    "SEC-17": ("app/ml/imaging/volumes.py", r"shell=True", "present"),
    "SEC-18": ("app/backend/main.py", r"production_problems\(\)", "missing"),
}

# SQL text built from strings. The only allowed one inserts column names from a fixed tuple.
_SQL_FROM_STRINGS = re.compile(r"""(execute|executemany)\(\s*(f["']|["'][^"']*["']\s*(%|\+|\.format))""")
_SQL_ALLOWED = ('conn.execute(f"ALTER TABLE sessions ADD COLUMN {column} TEXT")',)


def sql_built_from_strings() -> list:
    """file:line of every SQL statement whose text is built from strings (SEC-00)."""
    found = []
    for folder, _, files in os.walk(os.path.join(ROOT, "app")):
        if "node_modules" in folder:
            continue
        for name in files:
            if not name.endswith(".py"):
                continue
            path = os.path.join(folder, name)
            for n, line in enumerate(open(path, encoding="utf-8"), 1):
                if _SQL_FROM_STRINGS.search(line) and line.strip() not in _SQL_ALLOWED:
                    found.append(f"{os.path.relpath(path, ROOT)}:{n}")
    return found


def register_status() -> dict:
    """id -> status, from the register's summary table."""
    rows = re.findall(r"^\| (SEC-\d+) \|[^|]*\|[^|]*\| ([^|]+?) \|", _read(os.path.relpath(REGISTER, ROOT)), re.M)
    return dict(rows)


def check() -> list:
    """(id, present, register status, problem or '') per detectable issue."""
    status = register_status()
    results = []
    for sec_id, (rel, pattern, mode) in DETECTORS.items():
        found = bool(re.search(pattern, _read(rel)))
        present = found if mode == "present" else not found
        registered = status.get(sec_id, "missing from register")
        problem = ""
        if present and registered == "Fixed":
            problem = "register says Fixed, but the code still has it"
        elif not present and registered == "Open":
            problem = "no longer found in the code: verify and mark Fixed"
        elif registered == "missing from register":
            problem = "add it to the register"
        results.append((sec_id, present, registered, problem))
    sql = sql_built_from_strings()
    results.append(("SEC-00", bool(sql), status.get("SEC-00", "missing from register"),
                    f"SQL built from strings at {', '.join(sql)}" if sql else ""))
    return results


def main() -> int:
    results = check()
    print(f"{'ID':<7} {'in code':<9} {'register':<13} note")
    for sec_id, present, registered, problem in results:
        print(f"{sec_id:<7} {'present' if present else 'not found':<9} {registered:<13} {problem}")
    status = register_status()
    manual = sorted(set(status) - {r[0] for r in results})
    print(f"\nNot detectable in code, check by hand: {', '.join(manual)}")
    open_high = [s for s in status if status[s] == "Open"]
    print(f"Open issues: {len(open_high)}")
    return 1 if any(problem for *_, problem in results) else 0


if __name__ == "__main__":
    sys.exit(main())
