"""Unit tests for FastAPI federated learning API endpoints."""

import time
import unittest
from fastapi.testclient import TestClient
from backend.app.main import app


class TestBackendFederatedAPI(unittest.TestCase):
    """Test suite for /api/federated API endpoints."""

    def setUp(self):
        self.client = TestClient(app)

    def test_start_federated_endpoint_and_monitoring(self):
        """Test POST /api/federated/start validation and status retrieval."""
        # 1. Invalid payload (e.g. num_clients=0 returns 422 for Pydantic validation)
        invalid_resp = self.client.post("/api/federated/start", json={"num_clients": 0})
        self.assertIn(invalid_resp.status_code, (400, 422))

        # 2. Valid payload
        valid_payload = {
            "num_clients": 3,
            "clients_per_round": 3,
            "num_rounds": 2,
            "local_epochs": 1,
            "learning_rate": 0.001,
            "algorithm": "fedavg",
            "seed": 42,
        }
        response = self.client.post("/api/federated/start", json=valid_payload)
        self.assertEqual(response.status_code, 202)
        data = response.json()
        self.assertIn("job_id", data)
        self.assertEqual(data["status"], "started")
        job_id = data["job_id"]

        # Wait for simulation to finish
        time.sleep(4.0)

        # 3. GET /api/federated/{job_id}
        status_resp = self.client.get(f"/api/federated/{job_id}")
        self.assertEqual(status_resp.status_code, 200)
        status_data = status_resp.json()
        self.assertIn(status_data["status"], ("running", "completed"))

        # 4. GET /api/federated/{job_id}/rounds
        rounds_resp = self.client.get(f"/api/federated/{job_id}/rounds")
        self.assertEqual(rounds_resp.status_code, 200)

        # 5. GET /api/federated
        list_resp = self.client.get("/api/federated")
        self.assertEqual(list_resp.status_code, 200)
        self.assertGreaterEqual(len(list_resp.json()), 1)


if __name__ == "__main__":
    unittest.main()
