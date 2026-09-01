"""Unit tests for Phase 10.3 Role-Based Authorization in FedXAI."""

import unittest
from fastapi.testclient import TestClient
from backend.app.core.config import settings
from backend.app.core.security import Role, get_token_role
from backend.app.main import app


class TestAuthorization(unittest.TestCase):
    """Test suite verifying role resolution and endpoint authorization enforcement."""

    def setUp(self):
        self.client = TestClient(app)

    def test_role_resolution(self):
        """Verify tokens correctly resolve to ADMIN, RESEARCHER, CLIENT, or ANONYMOUS roles."""
        self.assertEqual(get_token_role("fedxai_admin_token_sec99"), Role.ADMIN)
        self.assertEqual(get_token_role("fedxai_demo_key_2026"), Role.RESEARCHER)
        self.assertEqual(get_token_role("token_hosp_a_89f1"), Role.CLIENT)
        self.assertEqual(get_token_role("unknown_untrusted_token"), Role.ANONYMOUS)
        self.assertEqual(get_token_role("public_access"), Role.ANONYMOUS)

    def test_endpoint_permission_enforcement(self):
        """Verify CLIENT role is forbidden from triggering training or FL simulations."""
        # 1. CLIENT token attempt to start centralized training -> 403 Forbidden
        client_headers = {"Authorization": "Bearer token_hosp_a_89f1"}
        resp_training = self.client.post(
            "/api/training/start",
            json={"model": "multimodal", "epochs": 2},
            headers=client_headers,
        )
        self.assertEqual(resp_training.status_code, 403)
        self.assertIn("Insufficient permissions", resp_training.json()["detail"])

        # 2. CLIENT token attempt to start federated learning -> 403 Forbidden
        resp_fl = self.client.post(
            "/api/federated/start",
            json={"num_clients": 3, "num_rounds": 2},
            headers=client_headers,
        )
        self.assertEqual(resp_fl.status_code, 403)

        # 3. RESEARCHER token attempt -> Allowed (202 Accepted)
        researcher_headers = {"Authorization": "Bearer fedxai_demo_key_2026"}
        resp_allowed = self.client.post(
            "/api/training/start",
            json={"model": "multimodal", "epochs": 1, "batch_size": 8},
            headers=researcher_headers,
        )
        self.assertEqual(resp_allowed.status_code, 202)


if __name__ == "__main__":
    unittest.main()
