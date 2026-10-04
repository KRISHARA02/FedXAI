"""Unit tests for configuration loading and validation."""

import unittest
from ml.config.config import Config, load_config


class TestConfig(unittest.TestCase):
    """Test cases for configuration loading."""

    def test_default_config_loading(self):
        """Test loading the default YAML configuration file."""
        config = load_config("app/ml/config/default.yaml")
        self.assertIsInstance(config, Config)
        self.assertEqual(config.seed, 42)
        self.assertIn("dataset", config.to_dict())
        self.assertIn("model", config.to_dict())
        self.assertIn("training", config.to_dict())
        self.assertIn("federated_learning", config.to_dict())
        self.assertIn("evaluation", config.to_dict())

    def test_config_structure(self):
        """Test required key structures within configuration sections."""
        config = load_config("app/ml/config/default.yaml")
        self.assertTrue(config.dataset.get("use_mock"))
        self.assertEqual(config.dataset.get("target", {}).get("num_classes"), 3)
        self.assertEqual(config.training.get("optimizer"), "adamw")
        self.assertGreaterEqual(config.federated_learning.get("num_clients"), 1)

    def test_nonexistent_config_throws_error(self):
        """Test raising FileNotFoundError on invalid config path."""
        with self.assertRaises(FileNotFoundError):
            load_config("nonexistent_path/config.yaml")


if __name__ == "__main__":
    unittest.main()
