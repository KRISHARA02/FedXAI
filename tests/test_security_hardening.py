"""Security hardening of the clinical node API (see docs/security/REGISTER.md)."""

import logging

import pytest
from fastapi.testclient import TestClient

from backend.core.config import settings
from ml.federated.transport.grpc_server import FederatedGRPCServer
from ml.utils.security_logger import SecurityAuditFilter


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    original = settings.DATA_DIR
    settings.DATA_DIR = str(tmp_path_factory.mktemp("node"))
    from backend import main

    with TestClient(main.app) as test_client:
        yield test_client
    settings.DATA_DIR = original
    main._rate_limit_store.clear()


def test_security_response_headers(client):
    headers = client.get("/api/health").headers
    assert headers["X-Content-Type-Options"] == "nosniff"
    assert headers["X-Frame-Options"] == "DENY"
    assert headers["Referrer-Policy"] == "strict-origin-when-cross-origin"
    assert "default-src 'none'" in headers["Content-Security-Policy"]  # SEC-09


def test_every_data_route_needs_a_session(client):
    """SEC-01, SEC-03: no anonymous access, and made-up or legacy-style tokens are refused."""
    for path in ("/api/patients", "/api/overview", "/api/consortium/runs", "/api/model-versions", "/api/audit"):
        assert client.get(path).status_code == 401, path
        for fake in ("token_hosp_anything", "fedxai_demo_key_2026", "fedxai_admin"):
            assert client.get(path, headers={"Authorization": f"Bearer {fake}"}).status_code == 401, (path, fake)


def test_legacy_research_endpoints_are_gone(client):
    """SEC-01, SEC-02, SEC-05: the open research routes and the email-OTP login no longer exist."""
    for method, path in (("get", "/api/training"), ("get", "/api/federated"), ("get", "/api/explainability/checkpoints"),
                         ("post", "/api/explainability/diagnose-file"), ("get", "/api/models"), ("get", "/api/datasets"),
                         ("get", "/api/status"), ("post", "/api/auth/send-otp"), ("post", "/api/auth/verify-otp")):
        assert getattr(client, method)(path).status_code in (404, 405), path


def test_session_cookie_is_httponly_and_strict(client):
    """SEC-09: the browser gets the session as a cookie page scripts cannot read; it signs the user in."""
    r = client.post("/api/auth/login", json={"username": "dr.rao", "password": settings.DEMO_PASSWORD})
    cookie = r.headers["set-cookie"].lower()
    assert "fedxai_session=" in cookie and "httponly" in cookie and "samesite=strict" in cookie
    assert client.get("/api/auth/me").json()["username"] == "dr.rao"  # sent back as a cookie, no header
    client.post("/api/auth/logout")
    client.cookies.clear()
    assert client.get("/api/auth/me").status_code == 401


def test_repeated_failed_sign_ins_lock_the_account(client):
    """SEC-11: after 5 wrong passwords even the right one is refused for a while."""
    from backend.api.routes import auth

    try:
        for _ in range(auth.MAX_FAILURES):
            assert client.post("/api/auth/login", json={"username": "admin", "password": "wrong"}).status_code == 401
        right = client.post("/api/auth/login", json={"username": "admin", "password": settings.DEMO_PASSWORD})
        assert right.status_code == 429
    finally:
        auth._failures.clear()


def test_payload_size_limit(client):
    headers = {"Content-Length": str(settings.MAX_REQUEST_SIZE_BYTES + 1024)}
    assert client.post("/api/patients", json={}, headers=headers).status_code == 413


def test_production_refuses_development_defaults(monkeypatch):
    """SEC-06, SEC-18: a production node does not start with the dev signing key or localhost origins."""
    monkeypatch.setattr(settings, "ENVIRONMENT", "production")
    monkeypatch.delenv("FEDXAI_SIGNING_KEY", raising=False)
    problems = settings.production_problems()
    assert any("FEDXAI_SIGNING_KEY" in p for p in problems) and any("localhost" in p for p in problems)
    monkeypatch.setenv("FEDXAI_SIGNING_KEY", "x" * 40)
    monkeypatch.setattr(settings, "CORS_ORIGINS", ["https://fedxai.hospital-a.example"])
    assert settings.production_problems() == []


def test_registry_needs_a_real_signing_key_outside_development(monkeypatch, tmp_path):
    from ml.model_registry import ModelRegistry, RegistryError

    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.delenv("FEDXAI_SIGNING_KEY", raising=False)
    with pytest.raises(RegistryError):
        ModelRegistry(root=str(tmp_path))


def test_no_demo_accounts_outside_development(monkeypatch, tmp_path):
    """SEC-07: demo users with a known password exist only in development."""
    from backend.core.database import get_connection
    from backend.core.seed import seed_demo_data

    monkeypatch.setattr(settings, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(settings, "ENVIRONMENT", "production")
    seed_demo_data()
    with get_connection() as conn:
        assert conn.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0


def test_grpc_tls_configuration():
    server = FederatedGRPCServer(host="127.0.0.1", port=50052, ssl_enabled=True,
                                 server_cert_path="nonexistent.crt", server_key_path="nonexistent.key")
    assert server.ssl_enabled and server.server_cert_path == "nonexistent.crt"


def test_security_logger_redaction():
    record = logging.LogRecord(name="TestLogger", level=logging.INFO, pathname="", lineno=0,
                               msg="Access granted for SUBJ_00123 with Bearer token_secret_99", args=(), exc_info=None)
    SecurityAuditFilter().filter(record)
    assert "[REDACTED_SUBJECT]" in record.msg and "Bearer [REDACTED_TOKEN]" in record.msg
