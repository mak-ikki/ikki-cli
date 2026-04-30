"""Tests for the full chat flow with streaming (T03).

Tests cover:
- Agent.run_stream yields chunks (streaming output)
- ChatCommand.run() in single-shot mode with streaming
- ChatCommand.run() in interactive mode with proper history accumulation
- Wiki context injection into message history
- --agent flag selecting specific agent
- Error handling with streaming fallback
"""

from __future__ import annotations

import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from ikki.agents.base import AgentConfig, BaseAgent
from ikki.chat.command import ChatCommand, create_chat_command
from ikki.chat.context import inject_wiki_context, load_wiki_context
from ikki.cli import app

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


@pytest.fixture()
def wiki_dir(tmp_path: Path) -> Path:
    """Create a temporary wiki directory with one sample page."""
    wiki = tmp_path / "wikis"
    wiki.mkdir()
    (wiki / "example.md").write_text(
        "---\ntitle: Example Page\n---\n\n"
        "# Example Page\n\nThis is wiki content.\n",
        encoding="utf-8",
    )
    return wiki


@pytest.fixture()
def mock_agent() -> MagicMock:
    """Create a mock agent suitable for ChatCommand."""
    agent = MagicMock()
    agent.run.return_value = "Hello from Aniki!"
    agent.run_stream.return_value = iter(["Hello ", "from ", "Aniki!"])
    agent.system_prompt = "You are Aniki."
    return agent


@pytest.fixture()
def runner() -> CliRunner:
    """Provide a Typer CliRunner for CLI invocation."""
    return CliRunner()


# ---------------------------------------------------------------------------
# BaseAgent.run_stream — streaming API
# ---------------------------------------------------------------------------


class TestBaseAgentRunStream:
    """Tests for BaseAgent.run_stream method."""

    def test_run_stream_yields_chunks(self) -> None:
        """run_stream yields text chunks from the agent's response."""
        config = AgentConfig(
            name="test",
            model_name="test-model",
            instructions="You are a test agent.",
        )

        mock_agent_instance = MagicMock()
        mock_agent_instance.run_stream_sync.return_value.stream_text.return_value = iter(
            ["chunk1 ", "chunk2"]
        )

        with patch("ikki.agents.base.Agent", return_value=mock_agent_instance):
            agent = BaseAgent(config=config)

        chunks = list(agent.run_stream([{"role": "user", "content": "hi"}]))

        assert len(chunks) >= 2
        full = "".join(chunks)
        assert "chunk1" in full
        assert mock_agent_instance.run_stream_sync.called

    def test_run_stream_empty_messages(self) -> None:
        """run_stream handles empty message list."""
        config = AgentConfig(
            name="test",
            model_name="test-model",
            instructions="You are a test agent.",
        )

        mock_agent_instance = MagicMock()
        mock_agent_instance.run_stream_sync.return_value.stream_text.return_value = iter(["hello"])

        with patch("ikki.agents.base.Agent", return_value=mock_agent_instance):
            agent = BaseAgent(config=config)

        chunks = list(agent.run_stream([]))
        assert len(chunks) >= 1
        assert chunks[0] == "hello"

    def test_run_stream_delegates_to_pydantic_ai(self) -> None:
        """run_stream calls run_stream_sync on the underlying agent."""
        config = AgentConfig(
            name="test",
            model_name="test-model",
            instructions="instructions",
        )

        mock_agent_instance = MagicMock()
        mock_agent_instance.run_stream_sync.return_value.stream_text.return_value = iter([])

        with patch("ikki.agents.base.Agent", return_value=mock_agent_instance):
            agent = BaseAgent(config=config)

        list(agent.run_stream([{"role": "user", "content": "hi"}]))
        mock_agent_instance.run_stream_sync.assert_called_once_with(
            [{"role": "user", "content": "hi"}]
        )


# ---------------------------------------------------------------------------
# ChatCommand — single-shot mode with streaming
# ---------------------------------------------------------------------------


class TestChatCommandStreaming:
    """Tests for streaming output in single-shot mode."""

    def test_single_shot_streams_response(self) -> None:
        """Streaming mode yields chunks and prints them sequentially."""
        agent = MagicMock()
        agent.run_stream.return_value = iter(["Hello", " ", "world"])
        agent.system_prompt = "You are Aniki."

        cmd = ChatCommand(agent)

        with patch("ikki.chat.command.typer_echo") as mock_echo:
            cmd.run(message="hi", stream=True)

        # Verify streaming was used
        agent.run_stream.assert_called_once()
        history = agent.run_stream.call_args[0][0]
        # User message is the last message in the history
        user_msgs = [m for m in history if m["role"] == "user"]
        assert len(user_msgs) == 1
        assert user_msgs[0]["content"] == "hi"

        # Verify chunks were echoed (check all calls regardless of nl)
        echo_calls = [c for c in mock_echo.call_args_list]
        echo_texts = [c.args[0] for c in echo_calls if c.args]
        assert any("Hello" in str(t) for t in echo_texts)

    def test_single_shot_streaming_with_nl_false(self) -> None:
        """Streaming uses nl=False for intermediate chunks."""
        agent = MagicMock()
        agent.run_stream.return_value = iter(["part1", "part2"])
        agent.system_prompt = "You are Aniki."

        cmd = ChatCommand(agent)

        with patch("ikki.chat.command.typer_echo") as mock_echo:
            cmd.run(message="hi", stream=True)

        # First echo: "\nAniki: " with nl=False
        # Then chunks: "part1", "part2" with nl=False
        # Final: newline with nl=True
        echo_calls = mock_echo.call_args_list
        # Check that some calls use nl=False (streaming output)
        nonewline_calls = [c for c in echo_calls if c.kwargs.get("nl", True) is False]
        assert len(nonewline_calls) >= 2  # prefix + at least one chunk

    def test_single_shot_fallback_on_stream_error(self) -> None:
        """RuntimeError during streaming causes SystemExit(1)."""
        agent = MagicMock()
        agent.run_stream.side_effect = RuntimeError("Stream unavailable")
        agent.system_prompt = "You are Aniki."

        cmd = ChatCommand(agent)

        with patch("ikki.chat.command.typer_echo") as mock_echo:
            with pytest.raises(SystemExit) as exc_info:
                cmd.run(message="hi", stream=True)

        assert exc_info.value.code == 1
        error_calls = [
            c for c in mock_echo.call_args_list
            if c.kwargs.get("err", False)
        ]
        assert len(error_calls) == 1
        assert "error" in error_calls[0].args[0].lower()

    def test_single_shot_no_stream(self) -> None:
        """Non-streaming mode uses run() directly."""
        agent = MagicMock()
        agent.run.return_value = "Hello from Aniki!"
        agent.system_prompt = "You are Aniki."

        cmd = ChatCommand(agent)

        with patch("ikki.chat.command.typer_echo") as mock_echo:
            cmd.run(message="hello", stream=False)

        agent.run.assert_called_once()
        agent.run_stream.assert_not_called()

        # Verify response was echoed
        echo_calls = mock_echo.call_args_list
        response_echo = [c for c in echo_calls if "Aniki: Hello from Aniki!" in str(c.args)]
        assert len(response_echo) == 1


# ---------------------------------------------------------------------------
# ChatCommand — interactive mode with history accumulation
# ---------------------------------------------------------------------------


class TestChatCommandInteractiveHistory:
    """Tests for interactive mode conversation flow with history."""

    def test_interactive_accumulates_conversation(self) -> None:
        """Multiple turns accumulate history correctly."""
        agent = MagicMock()
        agent.run_stream.side_effect = [
            iter(["First"]),
            iter(["Second"]),
        ]
        agent.system_prompt = "You are Aniki."

        cmd = ChatCommand(agent)

        with patch(
            "ikki.chat.command.input",
            side_effect=["hello", "follow up", "/exit"],
        ), patch("ikki.chat.command.typer_echo"):
            cmd.run(message=None, stream=True)

        # Should be called twice (once per non-exit message)
        assert agent.run_stream.call_count == 2

        # First call: just user message
        first_history = agent.run_stream.call_args_list[0][0][0]
        assert first_history[1]["role"] == "user"
        assert first_history[1]["content"] == "hello"

        # Second call: includes first exchange + second user message
        second_history = agent.run_stream.call_args_list[1][0][0]
        # Should have system prompt, first user+assistant, second user
        assert any(
            m["role"] == "assistant" and m["content"] == "First"
            for m in second_history
        )
        assert any(m["role"] == "user" and m["content"] == "follow up" for m in second_history)

    def test_interactive_agent_response_accumulated(self) -> None:
        """Agent responses are accumulated in history for next turns."""
        agent = MagicMock()
        agent.run_stream.side_effect = [
            iter(["response1"]),
            iter(["response2"]),
        ]
        agent.system_prompt = "You are Aniki."

        cmd = ChatCommand(agent)

        with patch(
            "ikki.chat.command.input",
            side_effect=["msg1", "msg2", "/exit"],
        ), patch("ikki.chat.command.typer_echo"):
            cmd.run(message=None, stream=True)

        # The second run_stream call should include "response1" as assistant
        second_history = agent.run_stream.call_args_list[1][0][0]
        assistant_messages = [m for m in second_history if m["role"] == "assistant"]
        assert len(assistant_messages) >= 1
        assert assistant_messages[0]["content"] == "response1"

    def test_interactive_exit_early(self) -> None:
        """Exit command stops the loop without sending to agent."""
        agent = MagicMock()
        agent.system_prompt = "You are Aniki."

        cmd = ChatCommand(agent)

        with patch(
            "ikki.chat.command.input", side_effect=["hello", "/quit"]
        ), patch("ikki.chat.command.typer_echo"):
            cmd.run(message=None, stream=True)

        agent.run_stream.assert_called_once()

    def test_interactive_empty_input_skipped(self) -> None:
        """Empty user input is skipped without sending to the agent."""
        agent = MagicMock()
        agent.run_stream.return_value = iter(["ok"])
        agent.system_prompt = "You are Aniki."

        cmd = ChatCommand(agent)

        with patch(
            "ikki.chat.command.input",
            side_effect=["", "", "hi", "/exit"],
        ), patch("ikki.chat.command.typer_echo"):
            cmd.run(message=None, stream=True)

        agent.run_stream.assert_called_once()
        call_history = agent.run_stream.call_args[0][0]
        users = [m for m in call_history if m["role"] == "user"]
        assert len(users) == 1
        assert users[0]["content"] == "hi"


# ---------------------------------------------------------------------------
# Wiki context injection in chat
# ---------------------------------------------------------------------------


class TestWikiContextInChat:
    """Tests for wiki context being injected into chat messages."""

    def test_wiki_context_in_single_shot_history(self, wiki_dir: Path) -> None:
        """Wiki context is injected into single-shot message history."""
        agent = MagicMock()
        agent.run_stream.return_value = iter(["response"])
        agent.system_prompt = "You are Aniki."

        cmd = ChatCommand(agent)

        mock_inject = MagicMock(
            side_effect=lambda msgs, wd=None: msgs + [
                {"role": "system", "content": "# Knowledge Base\n\nwiki data"}
            ]
        )

        with patch(
            "ikki.chat.command.inject_wiki_context",
            mock_inject,
        ), patch("ikki.chat.command.typer_echo"):
            cmd.run(message="hello", stream=True)

        # Verify the patched inject_wiki_context was called
        assert mock_inject.call_count == 1

    def test_history_includes_agent_system_prompt(self, wiki_dir: Path) -> None:
        """History always includes the agent's system prompt first."""
        agent = MagicMock()
        agent.run_stream.return_value = iter(["resp"])
        agent.system_prompt = "Custom system prompt"

        cmd = ChatCommand(agent)

        history = cmd._build_history("hello", history=[])
        assert history[0]["role"] == "system"
        assert history[0]["content"] == "Custom system prompt"

    def test_history_preserves_prior_turns(self) -> None:
        """Previous conversation turns are preserved in history."""
        agent = MagicMock()
        agent.run_stream.return_value = iter(["resp"])
        agent.system_prompt = "System"

        cmd = ChatCommand(agent)

        prior_history = [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "response1"},
        ]

        with patch(
            "ikki.chat.command.inject_wiki_context",
            side_effect=lambda msgs, wd=None: msgs + [
                {"role": "system", "content": "wiki"}
            ],
        ):
            history = cmd._build_history("second", prior_history)

        user_msgs = [m for m in history if m["role"] == "user"]
        assert len(user_msgs) == 2
        assert user_msgs[0]["content"] == "first"
        assert user_msgs[1]["content"] == "second"

        assistant_msgs = [m for m in history if m["role"] == "assistant"]
        assert len(assistant_msgs) == 1
        assert assistant_msgs[0]["content"] == "response1"


# ---------------------------------------------------------------------------
# --agent flag: agent selection
# ---------------------------------------------------------------------------


class TestAgentSelection:
    """Tests for --agent flag selecting specific agents."""

    def test_create_chat_command_uses_aniki_by_default(self) -> None:
        """Default agent is 'aniki'."""
        mock_registry = MagicMock()
        mock_registry.discover.return_value = ["aniki", "other"]
        mock_agent = MagicMock()
        mock_agent.system_prompt = "default"
        mock_registry.get.return_value = mock_agent

        with patch(
            "ikki.chat.command.AgentRegistry", return_value=mock_registry
        ):
            cmd = create_chat_command(agent_name="aniki")

        assert isinstance(cmd, ChatCommand)
        assert cmd.agent is mock_agent
        mock_registry.get.assert_called_with("aniki")

    def test_create_chat_command_selects_custom_agent(self) -> None:
        """Factory returns the requested agent."""
        mock_registry = MagicMock()
        mock_registry.discover.return_value = ["aniki", "helper"]
        mock_helper = MagicMock(system_prompt="helper prompt")
        mock_registry.get.return_value = mock_helper

        with patch(
            "ikki.chat.command.AgentRegistry", return_value=mock_registry
        ):
            cmd = create_chat_command(agent_name="helper")

        assert cmd.agent is mock_helper
        mock_registry.get.assert_called_with("helper")

    def test_create_chat_command_unknown_agent_exits(self) -> None:
        """Unknown agent name causes SystemExit."""
        mock_registry = MagicMock()
        mock_registry.discover.return_value = ["aniki"]

        with patch(
            "ikki.chat.command.AgentRegistry", return_value=mock_registry
        ), pytest.raises(SystemExit) as exc_info:
            create_chat_command(agent_name="nonexistent")

        assert exc_info.value.code == 1


# ---------------------------------------------------------------------------
# CLI integration: --agent flag
# ---------------------------------------------------------------------------


class TestCLIAgentFlag:
    """End-to-end CLI tests for --agent flag."""

    def test_chat_agent_flag_in_help(self, runner: CliRunner) -> None:
        """--agent appears in chat --help output."""
        result = runner.invoke(app, ["chat", "--help"])
        assert result.exit_code == 0
        assert "--agent" in result.stdout or "-a" in result.stdout

    def test_chat_agent_flag_passes_value(self, runner: CliRunner) -> None:
        """--agent value is passed to create_chat_command."""
        with patch(
            "ikki.chat.command.create_chat_command"
        ) as mock_create, patch(
            "ikki.chat.command.ChatCommand"
        ) as mock_cmd_class:
            mock_cmd_instance = MagicMock()
            mock_cmd_class.return_value = mock_cmd_instance

            runner.invoke(app, ["chat", "--agent", "custom"])

            mock_create.assert_called_once_with(agent_name="custom")


# ---------------------------------------------------------------------------
# Integration: full flow with mocked agent (no HTTP)
# ---------------------------------------------------------------------------


class TestFullChatFlow:
    """Integration tests using mocked agent (no PydanticAI HTTP calls)."""

    def test_full_single_shot_flow(self) -> None:
        """Complete single-shot flow: history → agent → streamed output."""
        mock_agent_instance = MagicMock()
        mock_agent_instance.run_stream_sync.return_value.stream_text.return_value = iter(
            ["streaming", " ", "test", " ", "response"]
        )
        mock_agent_instance.system_prompt = "You are a test agent."

        with patch("ikki.agents.base.Agent", return_value=mock_agent_instance):
            agent = BaseAgent(
                config=AgentConfig(
                    name="test",
                    model_name="test",
                    instructions="You are a test agent.",
                )
            )

        cmd = ChatCommand(agent)

        with patch("ikki.chat.command.typer_echo") as mock_echo:
            cmd.run(message="test message", stream=True)

        # Verify run_stream_sync was called
        mock_agent_instance.run_stream_sync.assert_called_once()
        call_history = mock_agent_instance.run_stream_sync.call_args[0][0]
        assert call_history[0]["role"] == "system"
        assert call_history[0]["content"] == "You are a test agent."
        assert call_history[1]["role"] == "user"
        assert call_history[1]["content"] == "test message"

        # Verify output was streamed
        assert "Aniki:" in str(mock_echo.call_args_list)

    def test_full_interactive_flow(self) -> None:
        """Full interactive flow: user → agent → response → accumulate."""
        mock_result1 = MagicMock()
        mock_result1.stream_text.return_value = iter(["first response"])

        mock_result2 = MagicMock()
        mock_result2.stream_text.return_value = iter(["second response"])

        mock_agent_instance = MagicMock()
        mock_agent_instance.run_stream_sync.side_effect = [
            mock_result1,
            mock_result2,
        ]
        mock_agent_instance.system_prompt = "You are a test agent."

        with patch("ikki.agents.base.Agent", return_value=mock_agent_instance):
            agent = BaseAgent(
                config=AgentConfig(
                    name="test",
                    model_name="test",
                    instructions="You are a test agent.",
                )
            )

        cmd = ChatCommand(agent)

        with patch(
            "ikki.chat.command.input",
            side_effect=["hello", "world", "/exit"],
        ), patch("ikki.chat.command.typer_echo"):
            cmd.run(message=None, stream=True)

        # Called twice: once for "hello", once for "world"
        assert mock_agent_instance.run_stream_sync.call_count == 2

        # Second call history should include first exchange
        second_history = mock_agent_instance.run_stream_sync.call_args_list[1][0][0]
        users = [m for m in second_history if m["role"] == "user"]
        assistants = [m for m in second_history if m["role"] == "assistant"]
        assert len(users) == 2
        assert users[0]["content"] == "hello"
        assert users[1]["content"] == "world"
        assert len(assistants) == 1
        assert assistants[0]["content"] == "first response"

    def test_streaming_with_empty_response(self) -> None:
        """Empty agent response is handled gracefully."""
        mock_result = MagicMock()
        mock_result.stream_text.return_value = iter([""])

        mock_agent_instance = MagicMock()
        mock_agent_instance.run_stream_sync.return_value = mock_result
        mock_agent_instance.system_prompt = "instructions"

        with patch("ikki.agents.base.Agent", return_value=mock_agent_instance):
            agent = BaseAgent(
                config=AgentConfig(
                    name="test",
                    model_name="test",
                    instructions="You are a test agent.",
                )
            )

        cmd = ChatCommand(agent)

        with patch("ikki.chat.command.typer_echo") as mock_echo:
            cmd.run(message="hi", stream=True)

        # Should not crash
        mock_agent_instance.run_stream_sync.assert_called_once()
        echo_texts = str(mock_echo.call_args_list)
        assert "Aniki:" in echo_texts
