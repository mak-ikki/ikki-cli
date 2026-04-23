"""Configuration system for ikki — loads from YAML with sensible defaults."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

DEFAULT_MODEL_URL = "http://localhost:8000/v1"
DEFAULT_MODEL_NAME = "microsoft/Warewolf-1.0-7B-001"
DEFAULT_API_KEY: str | None = None
DEFAULT_CONFIG_DIR = Path.home() / ".config" / "ikki"
DEFAULT_CONFIG_FILE = DEFAULT_CONFIG_DIR / "config.yaml"


@dataclass
class Config:
    """ikki configuration loaded from a YAML config file.

    Attributes:
        model_url: vLLM endpoint URL (OpenAI-compatible API).
        model_name: Model name to use for completions.
        api_key: Optional API key for authentication.
    """

    model_url: str = DEFAULT_MODEL_URL
    model_name: str = DEFAULT_MODEL_NAME
    api_key: str | None = DEFAULT_API_KEY

    @classmethod
    def load(cls, path: Path | str | None = None) -> Config:
        """Load configuration from a YAML file, falling back to defaults.

        Args:
            path: Path to the config YAML file. Defaults to
                ``~/.config/ikki/config.yaml``.

        Returns:
            A Config instance with merged defaults and file values.

        Raises:
            yaml.YAMLError: If the config file contains invalid YAML.
        """
        if path is None:
            path = DEFAULT_CONFIG_FILE
        else:
            path = Path(path)

        file_values: dict = {}

        if path.exists():
            try:
                with open(path, "r", encoding="utf-8") as f:
                    file_values = yaml.safe_load(f) or {}
                if not isinstance(file_values, dict):
                    logger.warning(
                        "Config file at %s did not contain a mapping; "
                        "ignoring contents and using defaults.",
                        path,
                    )
                    file_values = {}
            except yaml.YAMLError as exc:
                logger.error("Failed to parse config file %s: %s", path, exc)
                raise
        else:
            logger.info(
                "Config file not found at %s; using defaults.", path
            )

        # Validate known keys and warn about unexpected ones.
        known_keys = {"model_url", "model_name", "api_key"}
        extra_keys = set(file_values.keys()) - known_keys
        if extra_keys:
            logger.warning("Unknown config keys (ignored): %s", sorted(extra_keys))

        # Warn on missing expected keys so the user knows they're using defaults.
        for key in known_keys:
            if key not in file_values:
                logger.info("Using default for %s.", key)

        return cls(
            model_url=str(file_values.get("model_url", DEFAULT_MODEL_URL)),
            model_name=str(file_values.get("model_name", DEFAULT_MODEL_NAME)),
            api_key=file_values.get("api_key", DEFAULT_API_KEY),
        )

    def save(self, path: Path | str | None = None) -> None:
        """Write the current configuration to a YAML file.

        Args:
            path: Path to write the config. Defaults to the default config path.
        """
        if path is None:
            path = DEFAULT_CONFIG_FILE
        else:
            path = Path(path)

        path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "model_url": self.model_url,
            "model_name": self.model_name,
            "api_key": self.api_key,
        }

        with open(path, "w", encoding="utf-8") as f:
            yaml.dump(data, f, default_flow_style=False, sort_keys=False)
