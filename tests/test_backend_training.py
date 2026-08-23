"""Unit tests for FastAPI backend training API endpoints."""

import time
import unittest
from fastapi.testclient import TestClient
from backend.app.main import app


class TestBackendTrainingAPI(unittest.TestCase):
    """Test suite for /api/training API endpoints."""

    def setUp(self):
        self.client = TestClient(app)

    def test_start_training_endpoint_validation_and_success(self):
        """Test POST /api/training/start endpoint validation and successful creation."""
        # 1. Invalid payload
        invalid_resp = self.client.post("/api/training/start", json={"model": "invalid_model"})
        self.assertEqual(invalid_resp.status_code, 400)

        # 2. Valid payload
        valid_payload = {
            "model": "multimodal",
            "epochs": 2,
            "batch_size": 8,
            "learning_rate": 0.001,
            "seed": 42,
        }
        response = self.client.post("/api/training/start", json=valid_payload)
        self.assertEqual(response.status_code, 202)
        data = response.json()
        self.assertIn("job_id", data)
        self.assertEqual(data["status"], "queued")
        job_id = data["job_id"]

        # Wait for training to complete
        time.sleep(3.0)

        # 3. GET /api/training/{job_id}
        status_resp = self.client.get(f"/api/training/{job_id}")
        self.assertEqual(status_resp.status_code, 200)
        status_data = status_resp.json()
        self.assertIn(status_data["status"], ("running", "completed"))

        # 4. GET /api/training/{job_id}/metrics
        metrics_resp = self.client.get(f"/api/training/{job_id}/metrics")
        self.assertEqual(metrics_resp.status_code, 200)

        # 5. GET /api/training
        list_resp = self.client.get("/api/training")
        self.assertEqual(list_resp.status_code, 200)
        self.assertGreaterEqual(len(list_resp.json()), 1)

    def test_cancel_endpoint(self):
        """Test POST /api/training/{job_id}/cancel endpoint."""
        start_resp = self.client.post(
            "/api/training/start",
            json={"model": "multimodal", "epochs": 10, "batch_size": 8, "learning_rate": 0.001},
        )
        job_id = start_resp.json()["job_id"]

        cancel_resp = self.client.post(f"/api/training/{job_id}/cancel")
        self.assertEqual(cancel_resp.status_code, 200)
        self.assertIn("Cancellation request registered", cancel_resp.json()["message"])


if __name__ == "__main__":
    unittest.main()
