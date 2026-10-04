"""Configuration loader and manager for FedXAI."""

import os
from typing import Any, Dict, Optional
import yaml
from dotenv import load_dotenv

# Load environment variables from .env file if present
load_dotenv()


class Config:
    """Configuration wrapper providing structured access to settings loaded from a YAML file."""

    def __init__(self, config_dict: Dict[str, Any]) -> None:
        """Initialize configuration with a dictionary of settings.

        Args:
            config_dict: Raw dictionary parsed from YAML configuration file.
        """
        self._raw_config = config_dict
        self.seed: int = config_dict.get("seed", 42)
        self.dataset: Dict[str, Any] = config_dict.get("dataset", {})
        self.model: Dict[str, Any] = config_dict.get("model", {})
        self.training: Dict[str, Any] = config_dict.get("training", {})
        self.federated_learning: Dict[str, Any] = config_dict.get("federated_learning", {})
        self.evaluation: Dict[str, Any] = config_dict.get("evaluation", {})

    def get(self, key: str, default: Optional[Any] = None) -> Any:
        """Retrieve a specific top-level configuration key with optional fallback default.

        Args:
            key: Configuration key name.
            default: Default value if key is missing.

        Returns:
            The value associated with key, or default if missing.
        """
        return self._raw_config.get(key, default)

    def to_dict(self) -> Dict[str, Any]:
        """Return the raw configuration as a dictionary."""
        return self._raw_config


def load_config(config_path: Optional[str] = None) -> Config:
    """Load configuration from a YAML file.

    If config_path is omitted, attempts to read from the CONFIG_PATH environment variable,
    falling back to default.yaml next to this module.

    Args:
        config_path: Optional path to the YAML configuration file.

    Returns:
        Config: Config object initialized with parsed parameters.

    Raises:
        FileNotFoundError: If the specified configuration file does not exist.
    """
    if config_path is None:
        config_path = os.getenv("CONFIG_PATH", os.path.join(os.path.dirname(__file__), "default.yaml"))

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found at path: '{config_path}'")

    with open(config_path, "r", encoding="utf-8") as f:
        raw_dict = yaml.safe_load(f) or {}

    return Config(raw_dict)
