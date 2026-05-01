"""Tests for the Aniki agent (ikki/agents/aniki.py)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from ikki.agents.aniki import agent, config
from ikki.agents.base import AgentConfig, BaseAgent
from ikki.agents.registry import AgentRegistry

# ---------------------------------------------------------------------------
# Module-level exports
# ---------------------------------------------------------------------------


def test_aniki_module_exposes_config() -> None:
    """The aniki module exports a config of type AgentConfig."""
    assert isinstance(config, AgentConfig)
    assert config.name == "aniki"
    # model_name is None — falls back to app Config.default
    assert config.model_name is None
    assert len(config.instructions) > 100


def test_aniki_module_exposes_agent() -> None:
    """The aniki module exports an agent of type BaseAgent."""
    assert isinstance(agent, BaseAgent)
    assert agent.config.name == "aniki"


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------


def test_aniki_system_prompt_contains_ikki_identity() -> None:
    """The system prompt reflects IKKI identity and Aniki tone."""
    prompt = agent.system_prompt
    assert "Aniki" in prompt
    assert "aniki" in prompt.lower()
    assert "IKKI" in prompt or "ikki" in prompt.lower()


def test_aniki_system_prompt_contains_tone_instructions() -> None:
    """The system prompt includes pragmatisme, empathique, sans détour hints."""
    prompt = agent.system_prompt
    assert "pragmatic" in prompt.lower()
    assert "empath" in prompt.lower() or "empathy" in prompt.lower()
    assert "straight" in prompt.lower() or "honest" in prompt.lower()


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


def test_aniki_greet_returns_ikki_style() -> None:
    """The greet tool is registered on the Aniki agent."""
    tool_names = list(agent._agent.toolsets[0].tools.keys())
    assert "greet" in tool_names


def test_aniki_has_knowledge_tool() -> None:
    """Aniki has a knowledge-check tool for grounding conversations."""
    tool_names = list(agent._agent.toolsets[0].tools.keys())
    assert "knowlage_check" in tool_names


# ---------------------------------------------------------------------------
# Registry integration
# ---------------------------------------------------------------------------


def test_aniki_loads_from_registry() -> None:
    """The Aniki agent is discovered by AgentRegistry from the real agents dir."""
    agents_dir = Path(__file__).resolve().parents[1] / "ikki" / "agents"
    registry = AgentRegistry()
    names = registry.discover(agents_dir=agents_dir)
    assert "aniki" in names


def test_aniki_registry_get_returns_base_agent() -> None:
    """get('aniki') from the registry returns a BaseAgent instance."""
    agents_dir = Path(__file__).resolve().parents[1] / "ikki" / "agents"
    registry = AgentRegistry()
    registry.discover(agents_dir=agents_dir)
    aniki = registry.get("aniki")
    assert isinstance(aniki, BaseAgent)
    assert aniki.config.name == "aniki"


# ---------------------------------------------------------------------------
# Config correctness
# ---------------------------------------------------------------------------


def test_aniki_config_has_meaningful_instructions() -> None:
    """Instructions are detailed and cover identity, tone, and rules."""
    instructions = config.instructions
    # Check for key identity markers
    assert "big-brotherly" in instructions or "mentor" in instructions.lower()
    # Check for cultural references
    assert "brotherhood" in instructions.lower() or "loyalty" in instructions.lower()
    # Check for style rules
    assert "conci" in instructions.lower() or "less" in instructions.lower()


# ---------------------------------------------------------------------------
# Agent instantiation
# ---------------------------------------------------------------------------


def test_aniki_agent_has_model() -> None:
    """The agent has an OpenAI-compatible model configured."""
    from pydantic_ai.models.openai import OpenAIChatModel

    assert isinstance(agent._model, OpenAIChatModel)
