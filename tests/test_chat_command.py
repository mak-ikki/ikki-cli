"""Tests for the chat command (ikki/chat/command.py and CLI wiring)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from ikki.chat.command import ChatCommand, create_chat_command
from ikki.cli import app


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@pytest.fixture
def runner() -> CliRunner:
    """Provide a Typer CliRunner for CLI invocation."""
    return CliRunner()


def _mock_agent(response: str = "Hello from Aniki!") -> MagicMock:
    """Create a mock agent suitable for ChatCommand."""
    agent = MagicMock()
    agent.run.return_value = response
    agent.run_stream.return_value = iter([response])
    agent.system_prompt = "You are Aniki."
    return agent


# ---------------------------------------------------------------------------
# CLI: chat subcommand exists and accepts flags
# ---------------------------------------------------------------------------

class TestChatCLI:
    """Tests for the ``ikki chat`` CLI subcommand."""

    def test_chat_help_flag(self, runner: CliRunner) -> None:
        """chat --help prints help and exits 0."""
        result = runner.invoke(app, ["chat", "--help"])
        assert result.exit_code == 0
        assert "Usage:" in result.stdout
        assert "--message" in result.stdout or "-m" in result.stdout
        assert "--agent" in result.stdout or "-a" in result.stdout

    def test_chat_command_exists(self, runner: CliRunner) -> None:
        """Running 'ikki chat --help' shows chat in usage."""
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0
        assert "chat" in result.stdout

    def test_chat_no_args_enters_interactive_mode(self, runner: CliRunner) -> None:
        """Running 'ikki chat' without arguments enters interactive mode.

        In interactive mode the command reads from stdin — when stdin
        is empty (as in CliRunner), it gracefully exits after printing
        the welcome message and bye.
        """
        result = runner.invoke(app, ["chat"])
        assert result.exit_code == 0
        assert "Chatting with agent" in result.stdout
        assert "talk to your local LLM" in result.stdout


# ---------------------------------------------------------------------------
# ChatCommand: single-shot mode
# ---------------------------------------------------------------------------

class TestChatCommandSingleShot:
    """Tests for single-shot (``--message``) mode."""

    def test_single_shot_sends_message(self) -> None:
        """A message is sent to the agent and response is printed."""
        agent = _mock_agent("Hello from Aniki!")
        cmd = ChatCommand(agent)

        with patch("ikki.chat.command.typer_echo") as mock_echo:
            cmd.run(message="hello")

        # Verify agent.run_stream was called with correct history format
        agent.run_stream.assert_called_once()
        history = agent.run_stream.call_args[0][0]
        # System prompt + user message + optional wiki context
        user_msgs = [m for m in history if m["role"] == "user"]
        assert len(user_msgs) == 1
        assert user_msgs[0]["content"] == "hello"
        # System prompt is first
        assert history[0]["role"] == "system"

        # Verify response was echoed (chunk + trailing newline)
        echo_texts = [str(c.args[0]) for c in mock_echo.call_args_list if c.args]
        assert any("Hello from Aniki!" in t for t in echo_texts)

    def test_single_shot_no_message_arg(self) -> None:
        """Calling run() without message uses interactive mode."""
        agent = _mock_agent()
        cmd = ChatCommand(agent)

        # Interactive mode should prompt for input, not send to agent
        with patch(
            "ikki.chat.command.input", return_value="/exit"
        ), patch("ikki.chat.command.typer_echo"):
            cmd.run(message=None)

        # Agent should NOT be called in interactive mode when user exits
        agent.run_stream.assert_not_called()


# ---------------------------------------------------------------------------
# ChatCommand: error handling
# ---------------------------------------------------------------------------

class TestChatCommandErrorHandling:
    """Tests for graceful degradation when the LLM is unavailable."""

    def test_connection_error_exits_1(self) -> None:
        """ConnectionError prints a message and exits 1."""
        agent = _mock_agent()
        agent.run_stream.side_effect = ConnectionError("Connection refused")
        cmd = ChatCommand(agent)

        with patch("ikki.chat.command.typer_echo") as mock_echo:
            with pytest.raises(SystemExit) as exc_info:
                cmd.run(message="hello")

        assert exc_info.value.code == 1
        # Verify error was echoed to stderr (err=True)
        error_calls = [
            c for c in mock_echo.call_args_list if c.kwargs.get("err", False)
        ]
        assert len(error_calls) == 1
        assert "unreachable" in error_calls[0].args[0].lower()

    def test_runtime_error_exits_1(self) -> None:
        """RuntimeError prints a message and exits 1."""
        agent = _mock_agent()
        agent.run_stream.side_effect = RuntimeError("vLLM returned error 500")
        cmd = ChatCommand(agent)

        with patch("ikki.chat.command.typer_echo") as mock_echo:
            with pytest.raises(SystemExit) as exc_info:
                cmd.run(message="hello")

        assert exc_info.value.code == 1
        error_calls = [
            c for c in mock_echo.call_args_list if c.kwargs.get("err", False)
        ]
        assert len(error_calls) == 1
        assert "error" in error_calls[0].args[0].lower()

    def test_connection_error_in_interactive_mode_continues(self) -> None:
        """In interactive mode, connection errors print a message but don't crash."""
        agent = _mock_agent()
        agent.run_stream.side_effect = ConnectionError("Connection refused")
        cmd = ChatCommand(agent)

        with patch(
            "ikki.chat.command.input", side_effect=["hello", "/exit"]
        ), patch("ikki.chat.command.typer_echo") as mock_echo:
            cmd.run(message=None)

        # Should see the error echoed (not crash)
        error_calls = [
            c for c in mock_echo.call_args_list if c.kwargs.get("err", False)
        ]
        assert len(error_calls) == 1
        assert "unreachable" in error_calls[0].args[0].lower()

    def test_empty_input_skipped_in_interactive_mode(self) -> None:
        """Empty user input is skipped without sending to the agent."""
        agent = _mock_agent()
        cmd = ChatCommand(agent)

        with patch(
            "ikki.chat.command.input", side_effect=["", "hello", "/exit"]
        ), patch("ikki.chat.command.typer_echo"):
            cmd.run(message=None)

        # Agent should only be called once (for "hello", not for empty)
        assert agent.run_stream.call_count == 1
        history = agent.run_stream.call_args[0][0]
        assert history[1]["content"] == "hello"


# ---------------------------------------------------------------------------
# create_chat_command: factory function
# ---------------------------------------------------------------------------

class TestCreateChatCommand:
    """Tests for the create_chat_command factory."""

    def test_creates_command_for_valid_agent(self) -> None:
        """Factory returns a ChatCommand when the agent is found."""
        mock_registry = MagicMock()
        mock_registry.discover.return_value = ["aniki"]
        mock_registry.get.return_value = _mock_agent()

        with patch(
            "ikki.chat.command.AgentRegistry", return_value=mock_registry
        ):
            cmd = create_chat_command(agent_name="aniki")

        assert isinstance(cmd, ChatCommand)
        mock_registry.discover.assert_called_once()
        mock_registry.get.assert_called_once_with("aniki")

    def test_fails_for_unknown_agent(self) -> None:
        """Factory exits 1 when the agent is not found."""
        mock_registry = MagicMock()
        mock_registry.discover.return_value = ["aniki"]

        with patch(
            "ikki.chat.command.AgentRegistry", return_value=mock_registry
        ), pytest.raises(SystemExit) as exc_info:
            create_chat_command(agent_name="nonexistent")

        assert exc_info.value.code == 1

    def test_handles_no_discovered_agents(self) -> None:
        """Factory exits 1 when no agents are discovered."""
        mock_registry = MagicMock()
        mock_registry.discover.return_value = []

        with patch(
            "ikki.chat.command.AgentRegistry", return_value=mock_registry
        ), pytest.raises(SystemExit) as exc_info:
            create_chat_command(agent_name="aniki")

        assert exc_info.value.code == 1


# ---------------------------------------------------------------------------
# ChatCommand: interactive mode flow
# ---------------------------------------------------------------------------

class TestChatCommandInteractive:
    """Tests for interactive mode conversation flow."""

    def test_interactive_multiple_turns(self) -> None:
        """Multiple turns in interactive mode accumulate history correctly."""
        agent = _mock_agent("First response")
        agent.run_stream.side_effect = [
            iter(["First response"]),
            iter(["Second response"]),
        ]
        cmd = ChatCommand(agent)

        with patch(
            "ikki.chat.command.input",
            side_effect=["hello", "follow up", "/exit"],
        ), patch("ikki.chat.command.typer_echo"):
            cmd.run(message=None)

        # Should be called twice (once per non-exit message)
        assert agent.run_stream.call_count == 2
        # First call history ends with "hello"
        first_history = agent.run_stream.call_args_list[0][0][0]
        first_users = [m for m in first_history if m["role"] == "user"]
        assert len(first_users) == 1
        assert first_users[0]["content"] == "hello"
        # Second call history has both "hello" and "follow up"
        second_history = agent.run_stream.call_args_list[1][0][0]
        second_users = [m for m in second_history if m["role"] == "user"]
        assert len(second_users) == 2
        assert second_users[0]["content"] == "hello"
        assert second_users[1]["content"] == "follow up"

    def test_interactive_exit_with_slash_exit(self) -> None:
        """/exit terminates the loop."""
        agent = _mock_agent()
        cmd = ChatCommand(agent)

        with patch(
            "ikki.chat.command.input", side_effect=["hello", "/exit"]
        ), patch("ikki.chat.command.typer_echo"):
            cmd.run(message=None)

        agent.run_stream.assert_called_once()

    def test_interactive_exit_with_slash_quit(self) -> None:
        """/quit also terminates the loop."""
        agent = _mock_agent()
        cmd = ChatCommand(agent)

        with patch(
            "ikki.chat.command.input", side_effect=["hello", "/quit"]
        ), patch("ikki.chat.command.typer_echo"):
            cmd.run(message=None)

        agent.run_stream.assert_called_once()

    def test_system_prompt_in_history(self) -> None:
        """System prompt is included as the first message in history."""
        agent = _mock_agent()
        agent.system_prompt = "You are Aniki. Be helpful."
        cmd = ChatCommand(agent)

        with patch("ikki.chat.command.typer_echo"):
            cmd.run(message="test")

        history = agent.run_stream.call_args[0][0]
        assert history[0]["role"] == "system"
        assert history[0]["content"] == "You are Aniki. Be helpful."
