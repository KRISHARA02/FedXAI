"""Unit tests for client authentication and authorization in FedXAI Phase 8."""

import unittest
from backend.app.core.security import validate_client_credentials


class TestClientAuthentication(unittest.TestCase):
    """Test suite for client token validation."""

    def test_valid_and_invalid_client_tokens(self):
        """Verify registered client tokens succeed and unknown tokens are rejected."""
        # Valid registered token
        self.assertTrue(validate_client_credentials("client_1", "token_hosp_a_89f1"))
        self.assertTrue(validate_client_credentials("client_2", "token_hosp_b_32a4"))

        # Invalid token
        self.assertFalse(validate_client_credentials("client_1", "invalid_hacker_token"))


if __name__ == "__main__":
    unittest.main()
