"""Tests for ikki configuration system."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
import yaml

from ikki.config import Config, DEFAULT_API_KEY, DEFAULT_MODEL_NAME, DEFAULT_MODEL_URL


class TestConfigLoad:
    """Tests for Config.load() behavior."""

    def test_load_valid_config(self, tmp_path: Path) -> None:
        """Loading a valid config file returns the specified values."""
        config_file = tmp_path / "config.yaml"
        config_file.write_text(
            yaml.dump({
                "model_url": "http://example.com:8000/v1",
                "model_name": "my/custom-model",
                "api_key": "secret-key-123",
            })
        )

        cfg = Config.load(config_file)

        assert cfg.model_url == "http://example.com:8000/v1"
        assert cfg.model_name == "my/custom-model"
        assert cfg.api_key == "secret-key-123"

    def test_load_missing_file_returns_defaults(self, tmp_path: Path) -> None:
        """Loading a nonexistent config file returns all defaults."""
        config_file = tmp_path / "nonexistent.yaml"
        assert not config_file.exists()

        cfg = Config.load(config_file)

        assert cfg.model_url == DEFAULT_MODEL_URL
        assert cfg.model_name == DEFAULT_MODEL_NAME
        assert cfg.api_key == DEFAULT_API_KEY

    def test_load_invalid_yaml_raises(self, tmp_path: Path) -> None:
        """An invalid YAML file raises yaml.YAMLError."""
        config_file = tmp_path / "bad.yaml"
        config_file.write_text("{{{{invalid: yaml: [[[[")

        with pytest.raises(yaml.YAMLError):
            Config.load(config_file)

    def test_load_partial_config(self, tmp_path: Path) -> None:
        """A config file with only some keys fills in defaults for the rest."""
        config_file = tmp_path / "partial.yaml"
        config_file.write_text(yaml.dump({"model_url": "http://other:9000/v1"}))

        cfg = Config.load(config_file)

        assert cfg.model_url == "http://other:9000/v1"
        assert cfg.model_name == DEFAULT_MODEL_NAME
        assert cfg.api_key == DEFAULT_API_KEY

    def test_load_empty_file_returns_defaults(self, tmp_path: Path) -> None:
        """An empty config file behaves like a missing file."""
        config_file = tmp_path / "empty.yaml"
        config_file.write_text("")

        cfg = Config.load(config_file)

        assert cfg.model_url == DEFAULT_MODEL_URL
        assert cfg.model_name == DEFAULT_MODEL_NAME
        assert cfg.api_key == DEFAULT_API_KEY

    def test_load_non_dict_yaml_ignored(self, tmp_path: Path) -> None:
        """A YAML file with a non-dict top-level value is ignored; defaults are used."""
        config_file = tmp_path / "list.yaml"
        config_file.write_text("- item1\n- item2\n")

        cfg = Config.load(config_file)

        assert cfg.model_url == DEFAULT_MODEL_URL
        assert cfg.model_name == DEFAULT_MODEL_NAME


class TestConfigSave:
    """Tests for Config.save() behavior."""

    def test_save_and_reload(self, tmp_path: Path) -> None:
        """Saving a config and reloading it returns the same values."""
        cfg = Config(
            model_url="http://save-test:5000/v1",
            model_name="saved/model",
            api_key="saved-key",
        )

        config_file = tmp_path / "saved.yaml"
        cfg.save(config_file)

        cfg2 = Config.load(config_file)
        assert cfg2.model_url == cfg.model_url
        assert cfg2.model_name == cfg.model_name
        assert cfg2.api_key == cfg.api_key

    def test_save_creates_parent_directory(self, tmp_path: Path) -> None:
        """save() creates parent directories if they don't exist."""
        nested = tmp_path / "deep" / "nested" / "config.yaml"
        cfg = Config()
        cfg.save(nested)

        assert nested.exists()

    def test_save_with_none_api_key(self, tmp_path: Path) -> None:
        """A Config with api_key=None is saved as null in YAML."""
        cfg = Config(
            api_key=None,
            model_url="http://test:8000/v1",
            model_name="test/model",
        )
        config_file = tmp_path / "null_key.yaml"
        cfg.save(config_file)

        raw = yaml.safe_load(config_file.read_text())
        assert raw["api_key"] is None
        assert raw["model_url"] == "http://test:8000/v1"
        assert raw["model_name"] == "test/model"
