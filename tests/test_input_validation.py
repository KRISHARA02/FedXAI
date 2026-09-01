"""Unit tests for Phase 10.4 Input Validation in FedXAI."""

import unittest
from fastapi.testclient import TestClient
from backend.app.main import app


class TestInputValidation(unittest.TestCase):
    """Test suite verifying strict input schema validation across FastAPI endpoints."""

    def setUp(self):
        self.client = TestClient(app)
        self.auth_headers = {"Authorization": "Bearer fedxai_demo_key_2026"}

    def test_unsupported_model_rejection(self):
        """Verify invalid/unsupported model names are rejected with 422 or 400."""
        payload = {"model": "invalid_super_model", "epochs": 2}
        resp = self.client.post("/api/training/start", json=payload, headers=self.auth_headers)
        self.assertIn(resp.status_code, (400, 422))

    def test_negative_or_zero_epochs_rejection(self):
        """Verify negative or zero epoch counts are rejected."""
        for bad_epochs in [0, -5, -100]:
            payload = {"model": "multimodal", "epochs": bad_epochs}
            resp = self.client.post("/api/training/start", json=payload, headers=self.auth_headers)
            self.assertEqual(resp.status_code, 422)

    def test_negative_or_zero_batch_size_rejection(self):
        """Verify invalid mini-batch sizes are rejected."""
        for bad_batch in [0, -16]:
            payload = {"model": "multimodal", "batch_size": bad_batch}
            resp = self.client.post("/api/training/start", json=payload, headers=self.auth_headers)
            self.assertEqual(resp.status_code, 422)

    def test_nan_or_inf_float_parameter_rejection(self):
        """Verify NaN or Infinite float values in requests are rejected."""
        headers = {**self.auth_headers, "Content-Type": "application/json"}
        payload_raw = '{"num_clients": 3, "learning_rate": NaN}'
        resp = self.client.post("/api/federated/start", content=payload_raw, headers=headers)
        self.assertEqual(resp.status_code, 422)


    def test_invalid_client_count_rejection(self):
        """Verify client count <= 0 is rejected."""
        payload = {"num_clients": 0, "num_rounds": 2}
        resp = self.client.post("/api/federated/start", json=payload, headers=self.auth_headers)
        self.assertEqual(resp.status_code, 422)


if __name__ == "__main__":
    unittest.main()
