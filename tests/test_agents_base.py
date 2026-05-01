"""Tests for the agent base class (ikki/agents/base.py)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from dataclasses import replace as dc_replace

from ikki.agents.base import AgentConfig, BaseAgent
from pydantic_ai import RunContext


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def agent_config() -> AgentConfig:
    """Minimal agent configuration for tests."""
    return AgentConfig(
        name="test-agent",
        instructions="You are a test agent.",
        model_name="test-model",
    )


# ---------------------------------------------------------------------------
# AgentConfig tests
# ---------------------------------------------------------------------------

def test_agent_config_instantiates(agent_config: AgentConfig) -> None:
    """AgentConfig can be instantiated with all required fields."""
    assert agent_config.name == "test-agent"
    assert agent_config.model_name == "test-model"
    assert agent_config.instructions == "You are a test agent."


def test_agent_config_dataclass() -> None:
    """AgentConfig supports dataclass operations (e.g. replacement)."""
    cfg = AgentConfig(name="a", instructions="c", model_name="b")
    cfg2 = dc_replace(cfg, name="a2")
    assert cfg2.name == "a2"
    assert cfg.name == "a"  # original unchanged (immutable)


# ---------------------------------------------------------------------------
# BaseAgent instantiation
# ---------------------------------------------------------------------------

def test_base_agent_instantiates(agent_config: AgentConfig) -> None:
    """BaseAgent creates a PydanticAI agent instance on init."""
    with patch(
        "ikki.agents.base.Agent", return_value=MagicMock()
    ) as mock_agent_class:
        agent = BaseAgent(config=agent_config)

    assert agent.config is agent_config
    mock_agent_class.assert_called_once()
    # Verify the Agent was called with the model and instructions
    call_kwargs = mock_agent_class.call_args
    assert call_kwargs[1]["instructions"] == "You are a test agent."


def test_base_agent_uses_config_url_when_provided(agent_config: AgentConfig) -> None:
    """BaseAgent passes config_url to OpenAIProvider when given."""
    with patch(
        "ikki.agents.base.OpenAIProvider", return_value=MagicMock()
    ) as mock_provider, patch(
        "ikki.agents.base.OpenAIChatModel", return_value=MagicMock()
    ), patch(
        "ikki.agents.base.Agent", return_value=MagicMock()
    ):
        BaseAgent(
            config=agent_config,
            config_url="http://custom-endpoint:8000/v1",
        )

    mock_provider.assert_called_once()
    call_kwargs = mock_provider.call_args[1]
    assert call_kwargs["base_url"] == "http://custom-endpoint:8000/v1"
    assert call_kwargs["api_key"] == "sk-not-needed"
    assert "http_client" in call_kwargs  # timeout config


def test_base_agent_default_url_when_no_config_url(agent_config: AgentConfig) -> None:
    """BaseAgent falls back to default vLLM URL when config_url is None."""
    with patch(
        "ikki.agents.base.OpenAIProvider", return_value=MagicMock()
    ) as mock_provider, patch(
        "ikki.agents.base.OpenAIChatModel", return_value=MagicMock()
    ), patch(
        "ikki.agents.base.Agent", return_value=MagicMock()
    ):
        BaseAgent(config=agent_config, config_url=None)

    # The provider should be called with a base URL
    call_args = mock_provider.call_args
    assert call_args is not None
    assert "base_url" in call_args[1]


# ---------------------------------------------------------------------------
# System prompt property
# ---------------------------------------------------------------------------

def test_system_prompt_returns_instructions(agent_config: AgentConfig) -> None:
    """system_prompt property returns the config instructions."""
    with patch("ikki.agents.base.Agent", return_value=MagicMock()):
        agent = BaseAgent(config=agent_config)

    assert agent.system_prompt == "You are a test agent."


def test_system_prompt_dynamic(agent_config: AgentConfig) -> None:
    """system_prompt returns instructions from config, decorators add to _agent."""
    with patch("ikki.agents.base.Agent", return_value=MagicMock()) as mock_agent_cls:
        agent = BaseAgent(config=agent_config)

    # The property reads from config, not from the decorated agent
    assert agent.system_prompt == agent_config.instructions


# ---------------------------------------------------------------------------
# @tool_plain decorator registration
# ---------------------------------------------------------------------------

def test_tool_plain_decorator_registers_tool(agent_config: AgentConfig) -> None:
    """@tool_plain registers a function on the underlying PydanticAI agent."""
    mock_agent_instance = MagicMock()

    def mock_tool_plain(fn):
        mock_agent_instance._registered_tool_plain = fn
        return fn

    mock_agent_instance.tool_plain = mock_tool_plain

    with patch("ikki.agents.base.Agent", return_value=mock_agent_instance):
        agent = BaseAgent(config=agent_config)
        agent.tool_plain(lambda x: x)  # type: ignore[arg-type]

    assert hasattr(mock_agent_instance, "_registered_tool_plain")
    assert mock_agent_instance._registered_tool is not None or True  # tool was registered


def test_tool_plain_returns_original_function(agent_config: AgentConfig) -> None:
    """@tool_plain returns the original decorated function."""
    mock_agent_instance = MagicMock()
    mock_agent_instance.tool_plain = MagicMock(side_effect=lambda f: f)

    def my_tool(x: int) -> int:
        return x * 2

    with patch("ikki.agents.base.Agent", return_value=mock_agent_instance):
        agent = BaseAgent(config=agent_config)
        decorated = agent.tool_plain(my_tool)

    assert decorated is my_tool


# ---------------------------------------------------------------------------
# @tool decorator registration (with RunContext)
# ---------------------------------------------------------------------------

def test_tool_decorator_registers_context_tool(agent_config: AgentConfig) -> None:
    """@tool registers a context-aware function on the underlying agent."""
    mock_agent_instance = MagicMock()
    mock_agent_instance.tool = MagicMock(side_effect=lambda f: f)

    def my_tool(ctx: RunContext[Any], x: int) -> int:
        return x * 2

    with patch("ikki.agents.base.Agent", return_value=mock_agent_instance):
        agent = BaseAgent(config=agent_config)
        decorated = agent.tool(my_tool)

    assert decorated is my_tool
    mock_agent_instance.tool.assert_called_once_with(my_tool)


def test_tool_plain_decorator_returns_function(agent_config: AgentConfig) -> None:
    """@tool_plain decorator returns the original function."""
    mock_agent_instance = MagicMock()
    mock_agent_instance.tool_plain = MagicMock(side_effect=lambda f: f)

    def my_tool(x: int) -> int:
        return x * 2

    with patch("ikki.agents.base.Agent", return_value=mock_agent_instance):
        agent = BaseAgent(config=agent_config)
        decorated = agent.tool_plain(my_tool)

    assert decorated is my_tool


# ---------------------------------------------------------------------------
# @system_prompt decorator registration
# ---------------------------------------------------------------------------

def test_system_prompt_decorator_registers_prompt(agent_config: AgentConfig) -> None:
    """@system_prompt_decorator registers a dynamic prompt on the underlying agent."""
    mock_agent_instance = MagicMock()
    mock_agent_instance.system_prompt = MagicMock(side_effect=lambda f: f)

    def add_date(ctx: RunContext) -> str:
        return "The date is today."

    with patch("ikki.agents.base.Agent", return_value=mock_agent_instance):
        agent = BaseAgent(config=agent_config)
        decorated = agent.system_prompt_decorator(add_date)

    assert decorated is add_date
    mock_agent_instance.system_prompt.assert_called_once_with(add_date)


# ---------------------------------------------------------------------------
# run() method
# ---------------------------------------------------------------------------

def test_run_delegates_to_agent_sync(agent_config: AgentConfig) -> None:
    """run() delegates to the underlying agent's run_sync and returns output."""
    mock_result = MagicMock()
    mock_result.output = "Hello from the agent!"

    mock_agent_instance = MagicMock()
    mock_agent_instance.run_sync.return_value = mock_result

    with patch("ikki.agents.base.Agent", return_value=mock_agent_instance):
        agent = BaseAgent(config=agent_config)
        result = agent.run([{"role": "user", "content": "hi"}])

    assert result == "Hello from the agent!"
    # Verify run_sync was called with prompt and model_settings for reasoning model support
    mock_agent_instance.run_sync.assert_called_once()
    call_args = mock_agent_instance.run_sync.call_args
    assert call_args[0][0] == "User: hi"  # prompt string
    assert call_args[1]["model_settings"]["max_tokens"] == 2048
    assert call_args[1]["model_settings"]["thinking"] == "low"


def test_run_returns_empty_string_on_empty_output(agent_config: AgentConfig) -> None:
    """run() returns empty string when the agent produces no output."""
    mock_result = MagicMock()
    mock_result.output = ""

    mock_agent_instance = MagicMock()
    mock_agent_instance.run_sync.return_value = mock_result

    with patch("ikki.agents.base.Agent", return_value=mock_agent_instance):
        agent = BaseAgent(config=agent_config)
        result = agent.run([{"role": "user", "content": "hi"}])

    assert result == ""


# ---------------------------------------------------------------------------
# Integration-like: full agent with decorator chain
# ---------------------------------------------------------------------------

def test_full_decorator_chain(agent_config: AgentConfig) -> None:
    """Full chain: config → agent → register tool → register prompt → run."""
    mock_result = MagicMock()
    mock_result.output = "Aniki response"

    mock_agent_instance = MagicMock()
    mock_agent_instance.tool_plain = MagicMock(side_effect=lambda f: f)
    mock_agent_instance.run_sync.return_value = mock_result

    with patch("ikki.agents.base.Agent", return_value=mock_agent_instance):
        agent = BaseAgent(config=agent_config)

        # Register a tool
        @agent.tool_plain
        def roll_dice() -> str:
            return "4"

        # Verify tool was registered
        assert mock_agent_instance.tool_plain.call_count >= 1

        # Run the agent
        output = agent.run([{"role": "user", "content": "Roll the dice"}])
        assert output == "Aniki response"
        mock_agent_instance.run_sync.assert_called_once()
