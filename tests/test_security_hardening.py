"""Unit tests for Phase 10 Security Hardening in FedXAI."""

import logging
import unittest
from fastapi.testclient import TestClient

from backend.app.core.config import settings
from backend.app.core.security import validate_client_credentials, verify_api_authorization
from backend.app.main import app
from backend.app.schemas.explainability import ExplainabilityRequest
from backend.app.services.explainability_service import ExplainabilityService
from ml.federated.transport.grpc_client import FederatedGRPCClientNode
from ml.federated.transport.grpc_server import FederatedGRPCServer
from ml.utils.security_logger import SecurityAuditFilter, get_security_logger


class TestSecurityHardening(unittest.TestCase):
    """Test suite verifying all Phase 10 security hardening features."""

    def setUp(self):
        self.client = TestClient(app)

    def test_security_response_headers(self):
        """Verify presence of HTTP security headers on API responses."""
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(response.headers.get("X-Frame-Options"), "DENY")
        self.assertEqual(response.headers.get("X-XSS-Protection"), "1; mode=block")
        self.assertEqual(response.headers.get("Referrer-Policy"), "strict-origin-when-cross-origin")

    def test_path_traversal_prevention(self):
        """Verify checkpoint path traversal attempts are rejected."""
        service = ExplainabilityService()

        # Attempt path traversal
        bad_paths = [
            "../../../etc/passwd",
            "..\\..\\Windows\\System32\\cmd.exe",
            "/etc/passwd",
            "C:\\Windows\\System32\\config\\SAM",
        ]
        for bad_path in bad_paths:
            req = ExplainabilityRequest(checkpoint_path=bad_path, sample_index=0)
            with self.assertRaises(ValueError) as ctx:
                service.explain_sample(req)
            self.assertIn("Access denied", str(ctx.exception))


    def test_authentication_enforcement(self):
        """Verify authorization token requirements and invalid credential rejection."""
        # 1. Invalid Bearer token should always be rejected (401)
        resp_invalid = self.client.get(
            "/api/explainability/checkpoints",
            headers={"Authorization": "Bearer invalid_hacker_token"},
        )
        self.assertEqual(resp_invalid.status_code, 401)

        # 2. Valid Bearer token accepted
        resp_valid = self.client.get(
            "/api/explainability/checkpoints",
            headers={"Authorization": "Bearer fedxai_demo_key_2026"},
        )
        self.assertEqual(resp_valid.status_code, 200)

        # 3. Enforced REQUIRE_AUTH mode rejects missing credentials
        orig_auth = settings.REQUIRE_AUTH
        try:
            settings.REQUIRE_AUTH = True
            resp_missing = self.client.get("/api/explainability/checkpoints")
            self.assertEqual(resp_missing.status_code, 401)
        finally:
            settings.REQUIRE_AUTH = orig_auth

    def test_payload_size_limit(self):
        """Verify requests exceeding max payload size return 413 Payload Too Large."""
        headers = {"Content-Length": str(settings.MAX_REQUEST_SIZE_BYTES + 1024)}
        response = self.client.post("/api/training/start", json={"model": "multimodal"}, headers=headers)
        self.assertEqual(response.status_code, 413)

    def test_grpc_tls_configuration(self):
        """Verify gRPC server and client accept TLS parameters."""
        server = FederatedGRPCServer(
            host="127.0.0.1",
            port=50052,
            ssl_enabled=True,
            server_cert_path="nonexistent.crt",
            server_key_path="nonexistent.key",
        )
        self.assertTrue(server.ssl_enabled)
        self.assertEqual(server.server_cert_path, "nonexistent.crt")

    def test_security_logger_redaction(self):
        """Verify security logger redacts tokens and subject IDs."""
        sec_filter = SecurityAuditFilter()
        record = logging.LogRecord(
            name="TestLogger",
            level=logging.INFO,
            pathname="",
            lineno=0,
            msg="Access granted for SUBJ_00123 with Bearer token_secret_99",
            args=(),
            exc_info=None,
        )
        sec_filter.filter(record)
        self.assertIn("[REDACTED_SUBJECT]", record.msg)
        self.assertIn("Bearer [REDACTED_TOKEN]", record.msg)


if __name__ == "__main__":
    unittest.main()
