"""Append-only, tamper-evident audit log (FR-19).

Each entry stores the hash of the previous entry, and its own hash covers its
content plus that previous hash. Editing or deleting any row breaks the chain
from that point on, which verify_chain() reports.
"""

import hashlib
import json
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import List, Optional

from backend.core.database import get_connection

GENESIS = "0" * 64
# Set per HTTP request by backend.main, so the entries one request causes can be found together.
request_id: ContextVar[Optional[str]] = ContextVar("audit_request_id", default=None)


def _entry_hash(prev_hash: str, ts: str, actor: str, action: str, target: Optional[str], detail_json: str) -> str:
    content = json.dumps([prev_hash, ts, actor, action, target, detail_json], separators=(",", ":"))
    return hashlib.sha256(content.encode()).hexdigest()


def record(actor: str, action: str, target: Optional[str] = None, **detail) -> None:
    """Append an entry. Callers add role, hospital_id, result and reason to `detail` where they apply."""
    if request_id.get() and "request_id" not in detail:
        detail["request_id"] = request_id.get()
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    detail_json = json.dumps(detail, sort_keys=True, default=str)
    with get_connection() as conn:
        row = conn.execute("SELECT hash FROM audit_log ORDER BY id DESC LIMIT 1").fetchone()
        prev_hash = row["hash"] if row else GENESIS
        conn.execute(
            "INSERT INTO audit_log (ts, actor, action, target, detail_json, prev_hash, hash) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (ts, actor, action, target, detail_json, prev_hash, _entry_hash(prev_hash, ts, actor, action, target, detail_json)),
        )


def recent(limit: int = 50, action: Optional[str] = None) -> List[dict]:
    query = "SELECT id, ts, actor, action, target, detail_json FROM audit_log"
    params: list = []
    if action:
        query += " WHERE action = ?"
        params.append(action)
    query += " ORDER BY id DESC LIMIT ?"
    params.append(limit)
    with get_connection() as conn:
        rows = conn.execute(query, params).fetchall()
    return [{**dict(r), "detail": json.loads(r["detail_json"])} for r in rows]


def verify_chain() -> dict:
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM audit_log ORDER BY id").fetchall()
    prev = GENESIS
    for row in rows:
        expected = _entry_hash(prev, row["ts"], row["actor"], row["action"], row["target"], row["detail_json"])
        if row["prev_hash"] != prev or row["hash"] != expected:
            return {"intact": False, "entries": len(rows), "first_broken_id": row["id"]}
        prev = row["hash"]
    return {"intact": True, "entries": len(rows), "first_broken_id": None}
