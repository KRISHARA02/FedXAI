"""Unit tests for FastAPI backend API endpoints."""

import unittest
from fastapi.testclient import TestClient
from backend.app.main import app


class TestBackendAPI(unittest.TestCase):
    """Test suite verifying backend API endpoints."""

    def setUp(self):
        """Initialize FastAPI TestClient."""
        self.client = TestClient(app)

    def test_health_endpoint(self):
        """Test GET /api/health endpoint."""
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "ok")
        self.assertIn("environment", data)
        self.assertIn("version", data)

    def test_models_endpoint(self):
        """Test GET /api/models endpoint."""
        response = self.client.get("/api/models")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("models", data)
        models = data["models"]
        self.assertGreaterEqual(len(models), 3)

        # Check MRI model status
        mri_model = next((m for m in models if m["id"] == "mri_encoder"), None)
        self.assertIsNotNone(mri_model)
        self.assertEqual(mri_model["status"], "ready")

        # Check Clinical model status
        clinical_model = next((m for m in models if m["id"] == "clinical_net"), None)
        self.assertIsNotNone(clinical_model)
        self.assertEqual(clinical_model["status"], "ready")

        # Check Multimodal status
        multimodal = next((m for m in models if m["id"] == "multimodal_fusion"), None)
        self.assertIsNotNone(multimodal)
        self.assertEqual(multimodal["status"], "ready")

    def test_datasets_endpoint(self):
        """Test GET /api/datasets endpoint."""
        response = self.client.get("/api/datasets")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("datasets", data)
        datasets = data["datasets"]
        self.assertGreaterEqual(len(datasets), 1)

        ds = datasets[0]
        self.assertEqual(ds["id"], "mock_adni_dataset")
        self.assertTrue(ds["is_mock"])
        self.assertEqual(ds["num_classes"], 3)

    def test_status_endpoint(self):
        """Test GET /api/status endpoint."""
        response = self.client.get("/api/status")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["project_name"], "FedXAI")
        self.assertIn("phases", data)
        self.assertIn("active_components", data)
        self.assertEqual(data["active_components"]["mri_encoder"], "Ready")
        self.assertEqual(data["active_components"]["clinical_net"], "Ready")
        self.assertEqual(data["active_components"]["multimodal_fusion"], "Ready")


if __name__ == "__main__":
    unittest.main()
