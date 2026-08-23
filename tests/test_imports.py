"""Unit tests verifying all project modules and package imports."""

import unittest


class TestImports(unittest.TestCase):
    """Test cases for package imports."""

    def test_package_imports(self):
        """Verify that all core ml subpackages import cleanly."""
        import ml.config
        import ml.data
        import ml.evaluation
        import ml.explainability
        import ml.federated
        import ml.models
        import ml.training
        import ml.utils

        self.assertIsNotNone(ml.config)
        self.assertIsNotNone(ml.data)
        self.assertIsNotNone(ml.evaluation)
        self.assertIsNotNone(ml.explainability)
        self.assertIsNotNone(ml.federated)
        self.assertIsNotNone(ml.models)
        self.assertIsNotNone(ml.training)
        self.assertIsNotNone(ml.utils)


if __name__ == "__main__":
    unittest.main()
