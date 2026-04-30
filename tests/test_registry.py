"""Tests for the agent registry (ikki/agents/registry.py)."""

from __future__ import annotations

import importlib
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from ikki.agents.base import AgentConfig, BaseAgent
from ikki.agents.registry import AgentRegistry

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

AGENT_CONFIG = AgentConfig(
    name="test-agent",
    model_name="test-model",
    instructions="You are a test agent.",
)


def _make_fake_agent() -> MagicMock:
    """Return a mock BaseAgent for registry tests (avoids network calls)."""
    agent = MagicMock(spec=BaseAgent)
    agent.config = AGENT_CONFIG
    return agent


# ---------------------------------------------------------------------------
# discover — empty directory
# ---------------------------------------------------------------------------


def test_discover_empty_dir() -> None:
    """discover() returns [] when the directory has no agent modules."""
    with tempfile.TemporaryDirectory() as tmp:
        registry = AgentRegistry()
        names = registry.discover(agents_dir=Path(tmp))
        assert names == []
        assert registry.list() == []


# ---------------------------------------------------------------------------
# discover — module with AgentConfig and agent instance
# ---------------------------------------------------------------------------


def test_discover_with_agent_module() -> None:
    """discover() picks up a module that exposes config + agent."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        # Write a fake agent module
        (tmp_path / "my_agent.py").write_text(
            "from ikki.agents.base import AgentConfig, BaseAgent\n"
            "\n"
            "config = AgentConfig(\n"
            "    name='my-agent',\n"
            "    model_name='fake-model',\n"
            "    instructions='Do things.',\n"
            ")\n"
            "agent = BaseAgent(config)\n"
        )

        registry = AgentRegistry()
        names = registry.discover(agents_dir=tmp_path)
        assert names == ["my-agent"]
        assert "my-agent" in registry.list()

        agent = registry.get("my-agent")
        assert isinstance(agent, BaseAgent)
        assert agent.config.name == "my-agent"


# ---------------------------------------------------------------------------
# discover — module with factory function
# ---------------------------------------------------------------------------


def test_discover_with_create_agent_factory() -> None:
    """discover() calls create_agent(config) when no bare agent attr exists."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        (tmp_path / "factory_agent.py").write_text(
            "from ikki.agents.base import AgentConfig, BaseAgent\n"
            "\n"
            "config = AgentConfig(\n"
            "    name='factory-agent',\n"
            "    model_name='fake-model',\n"
            "    instructions='Via factory.',\n"
            ")\n"
            "\n"
            "def create_agent(cfg):\n"
            "    return BaseAgent(cfg)\n"
        )

        registry = AgentRegistry()
        names = registry.discover(agents_dir=tmp_path)
        assert names == ["factory-agent"]
        assert registry.get("factory-agent").config.name == "factory-agent"


# ---------------------------------------------------------------------------
# discover — skips non-agent modules
# ---------------------------------------------------------------------------


def test_discover_skips_non_agent_modules() -> None:
    """discover() ignores modules without an AgentConfig attr."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        # Module without config
        (tmp_path / "not_an_agent.py").write_text("FOO = 42\n")
        # Config-less agent module
        (tmp_path / "bare_module.py").write_text(
            "from ikki.agents.base import AgentConfig, BaseAgent\n"
            "x = 1\n"
        )

        registry = AgentRegistry()
        names = registry.discover(agents_dir=tmp_path)
        assert names == []


# ---------------------------------------------------------------------------
# discover — skips internal modules
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "filename", ["__init__.py", "base.py", "registry.py"]
)
def test_discover_skips_internal_modules(filename: str) -> None:
    """discover() never imports internal framework files."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        (tmp_path / filename).write_text("FOO = 1\n")

        registry = AgentRegistry()
        names = registry.discover(agents_dir=tmp_path)
        assert names == []


# ---------------------------------------------------------------------------
# get — found
# ---------------------------------------------------------------------------


def test_get_returns_agent_by_name() -> None:
    """get(name) returns the registered agent instance."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        (tmp_path / "gettest.py").write_text(
            "from ikki.agents.base import AgentConfig, BaseAgent\n"
            "config = AgentConfig(name='gettest', model_name='m', instructions='i')\n"
            "agent = BaseAgent(config)\n"
        )
        registry = AgentRegistry()
        registry.discover(agents_dir=tmp_path)
        agent = registry.get("gettest")
        assert isinstance(agent, BaseAgent)


# ---------------------------------------------------------------------------
# get — not found
# ---------------------------------------------------------------------------


def test_get_raises_keyerror_when_missing() -> None:
    """get(name) raises KeyError for an unknown agent name."""
    registry = AgentRegistry()
    with pytest.raises(KeyError, match="nonexistent"):
        registry.get("nonexistent")


# ---------------------------------------------------------------------------
# list — after discover
# ---------------------------------------------------------------------------


def test_list_returns_names() -> None:
    """list() returns the set of discovered agent names."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        (tmp_path / "alpha.py").write_text(
            "from ikki.agents.base import AgentConfig, BaseAgent\n"
            "config = AgentConfig(name='alpha', model_name='m', instructions='i')\n"
            "agent = BaseAgent(config)\n"
        )
        (tmp_path / "beta.py").write_text(
            "from ikki.agents.base import AgentConfig, BaseAgent\n"
            "config = AgentConfig(name='beta', model_name='m', instructions='i')\n"
            "agent = BaseAgent(config)\n"
        )

        registry = AgentRegistry()
        registry.discover(agents_dir=tmp_path)
        names = registry.list()
        assert set(names) == {"alpha", "beta"}


# ---------------------------------------------------------------------------
# list — empty
# ---------------------------------------------------------------------------


def test_list_empty_when_no_agents() -> None:
    """list() returns [] before any discover() or with an empty dir."""
    registry = AgentRegistry()
    assert registry.list() == []


# ---------------------------------------------------------------------------
# discover — from the real agents/ directory (no agents yet)
# ---------------------------------------------------------------------------


def test_discover_from_real_agents_dir() -> None:
    """discover() with the project's own agents/ dir finds the Aniki agent."""
    agents_dir = Path(__file__).resolve().parents[1] / "ikki" / "agents"
    registry = AgentRegistry()
    names = registry.discover(agents_dir=agents_dir)
    assert names == ["aniki"]


# ---------------------------------------------------------------------------
# discover — malformed module
# ---------------------------------------------------------------------------


def test_discover_skips_broken_module() -> None:
    """discover() logs a warning and skips modules that raise on import."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        (tmp_path / "broken.py").write_text("raise ImportError('boom')\n")

        registry = AgentRegistry()
        names = registry.discover(agents_dir=tmp_path)
        assert names == []
