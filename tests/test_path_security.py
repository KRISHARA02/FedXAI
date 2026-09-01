"""Unit tests for Phase 10.5 Path & Directory Traversal Security in FedXAI."""

import unittest
from backend.app.schemas.explainability import ExplainabilityRequest
from backend.app.services.explainability_service import ExplainabilityService


class TestPathSecurity(unittest.TestCase):
    """Test suite verifying directory traversal prevention and path boundary checks."""

    def setUp(self):
        self.service = ExplainabilityService()

    def test_relative_path_traversal(self):
        """Verify relative traversal sequences are rejected."""
        traversals = [
            "../experiments/best.pt",
            "../../data/mock/dataset.pt",
            "..\\..\\Windows\\System32\\cmd.exe",
            "experiments/../../secret.txt",
        ]
        for path in traversals:
            req = ExplainabilityRequest(checkpoint_path=path, sample_index=0)
            with self.assertRaises(ValueError) as ctx:
                self.service.explain_sample(req)
            self.assertIn("Access denied", str(ctx.exception))

    def test_encoded_traversal(self):
        """Verify URL-encoded traversal sequences are rejected."""
        encoded_paths = [
            "%2e%2e/experiments/best.pt",
            "%2e%2e%2f%2e%2e%2fetc/passwd",
        ]
        for path in encoded_paths:
            req = ExplainabilityRequest(checkpoint_path=path, sample_index=0)
            with self.assertRaises(ValueError) as ctx:
                self.service.explain_sample(req)
            self.assertIn("Access denied", str(ctx.exception))

    def test_unauthorized_directory_access(self):
        """Verify paths outside experiments/ and checkpoints/ are rejected."""
        unauthorized_paths = [
            "/etc/passwd",
            "C:\\Windows\\System32\\drivers\\etc\\hosts",
            "C:\\boot.ini",
        ]
        for path in unauthorized_paths:
            req = ExplainabilityRequest(checkpoint_path=path, sample_index=0)
            with self.assertRaises(ValueError) as ctx:
                self.service.explain_sample(req)
            self.assertIn("Access denied", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
