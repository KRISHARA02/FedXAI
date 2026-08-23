"""Unit tests for FastAPI Explainable AI API endpoints."""

import unittest
from fastapi.testclient import TestClient
from backend.app.main import app


class TestBackendExplainabilityAPI(unittest.TestCase):
    """Test suite for /api/explainability API endpoints."""

    def setUp(self):
        self.client = TestClient(app)

    def test_list_checkpoints_endpoint(self):
        """Test GET /api/explainability/checkpoints endpoint."""
        response = self.client.get("/api/explainability/checkpoints")
        self.assertEqual(response.status_code, 200)
        self.assertIsInstance(response.json(), list)

    def test_explain_endpoint(self):
        """Test POST /api/explainability/explain endpoint."""
        # Find available checkpoint
        checkpoints_resp = self.client.get("/api/explainability/checkpoints")
        self.assertEqual(checkpoints_resp.status_code, 200)
        checkpoints = checkpoints_resp.json()

        if checkpoints:
            ckpt_path = checkpoints[0]["path"]
            payload = {"checkpoint_path": ckpt_path, "sample_index": 0}
            response = self.client.post("/api/explainability/explain", json=payload)
            self.assertEqual(response.status_code, 200)
            data = response.json()

            self.assertIn("prediction", data)
            self.assertIn("imaging_explanation", data)
            self.assertIn("clinical_explanation", data)
            self.assertIn("multimodal_explanation", data)


if __name__ == "__main__":
    unittest.main()
