"""Tests for the Typer-based CLI (ikki/cli.py)."""

from __future__ import annotations

import sys
from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from ikki import __version__
from ikki.cli import app, run


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@pytest.fixture
def runner() -> CliRunner:
    """Provide a Typer CliRunner for CLI invocation."""
    return CliRunner()


# ---------------------------------------------------------------------------
# Version command
# ---------------------------------------------------------------------------

class TestVersionCommand:
    """Tests for the --version flag and version sub-command."""

    def test_version_flag_output(self, runner: CliRunner) -> None:
        """--version prints the version string and exits 0."""
        result = runner.invoke(app, ["--version"])
        assert result.exit_code == 0
        assert f"ikki, version {__version__}" in result.stdout

    def test_version_flag_exits_0(self, runner: CliRunner) -> None:
        """--version returns exit code 0."""
        result = runner.invoke(app, ["--version"])
        assert result.exit_code == 0

    def test_version_command(self, runner: CliRunner) -> None:
        """The 'version' subcommand prints the version and exits 0."""
        result = runner.invoke(app, ["version"])
        assert result.exit_code == 0
        assert f"ikki, version {__version__}" in result.stdout

    def test_version_flag_with_verbose(self, runner: CliRunner) -> None:
        """--version works alongside --verbose flag."""
        result = runner.invoke(app, ["--version", "--verbose"])
        assert result.exit_code == 0
        assert f"ikki, version {__version__}" in result.stdout


# ---------------------------------------------------------------------------
# Help / no-subcommand
# ---------------------------------------------------------------------------

class TestHelpAndDefaults:
    """Tests for help output and default callback behavior."""

    def test_no_subcommand_shows_help(self, runner: CliRunner) -> None:
        """Running without subcommands launches the TUI (mocked)."""
        mock_tui = MagicMock()
        with patch("ikki.tui.app.IkkiTUI", mock_tui):
            result = runner.invoke(app, [])
        assert result.exit_code == 0
        mock_tui.assert_called_once()

    def test_help_flag(self, runner: CliRunner) -> None:
        """--help prints help and exits 0."""
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0
        assert "Usage:" in result.stdout
        assert "chat" in result.stdout
        assert "ingest" in result.stdout

    def test_verbose_flag_accepted(self, runner: CliRunner) -> None:
        """--verbose flag does not cause an error on the main command."""
        with patch("ikki.tui.app.IkkiTUI"):
            result = runner.invoke(app, ["--verbose"])
        assert result.exit_code == 0


# ---------------------------------------------------------------------------
# Chat and ingest placeholder commands
# ---------------------------------------------------------------------------

class TestPlaceholderCommands:
    """Tests for the chat and ingest placeholder commands."""

    def test_chat_command_single_shot(self, runner: CliRunner) -> None:
        """chat command with --message sends the message via the agent."""
        mock_agent = MagicMock()
        mock_agent.run_stream.return_value = iter(["Hello", " world!"])
        mock_agent.system_prompt = "test agent"
        with patch(
            "ikki.chat.command.AgentRegistry",
            return_value=MagicMock(
                discover=lambda: ["aniki"],
                get=lambda name: mock_agent,
            ),
        ):
            result = runner.invoke(app, ["chat", "--message", "hello world"])
        assert "Chatting with agent" in result.output
        assert "Hello world!" in result.output

    def test_chat_command_no_args(self) -> None:
        """chat command without arguments enters interactive mode."""
        runner = CliRunner()
        result = runner.invoke(app, ["chat"])
        assert result.exit_code == 0
        assert "Chatting with agent" in result.output

    def test_ingest_command_echoes_path(self, runner: CliRunner, tmp_path: Path) -> None:
        """ingest command with a valid source dir runs the pipeline."""
        src = tmp_path / "src"
        src.mkdir()
        (src / "test.md").write_text("# Test", encoding="utf-8")
        with patch(
            "ikki.wiki.compile.LLMWiki.compile",
            return_value={"test": "---\ntitle: Test\nsources:\n  - test.md\n---\n\n# Test"},
        ):
            result = runner.invoke(app, ["ingest", str(src)])
        assert result.exit_code == 0, f"Output: {result.output}"
        assert "ingest" in result.output.lower() or "Scanned" in result.output

    def test_ingest_command_no_args(self) -> None:
        """ingest command without a path argument fails with a usage error."""
        runner = CliRunner()
        result = runner.invoke(app, ["ingest"])
        assert result.exit_code != 0


# ---------------------------------------------------------------------------
# Wiki doctor
# ---------------------------------------------------------------------------

class TestWikiDoctor:
    """Tests for the `ikki wiki doctor` CLI command."""

    def test_doctor_help(self, runner: CliRunner) -> None:
        """wiki doctor --help shows usage."""
        result = runner.invoke(app, ["wiki", "doctor", "--help"])
        assert result.exit_code == 0
        assert "Wikilinks" in result.output

    def test_doctor_empty_wiki(self, runner: CliRunner, tmp_path: Path) -> None:
        """wiki doctor on an empty wiki reports healthy."""
        wiki_dir = tmp_path / "wiki" / "wikis"
        wiki_dir.mkdir(parents=True)
        result = runner.invoke(app, ["wiki", "doctor", "--path", str(wiki_dir)])
        assert result.exit_code == 0
        assert "healthy" in result.output.lower()

    def test_doctor_broken_link(self, runner: CliRunner, tmp_path: Path) -> None:
        """wiki doctor detects broken links and exits non-zero."""
        wiki_dir = tmp_path / "wiki" / "wikis"
        wiki_dir.mkdir(parents=True)
        (wiki_dir / "page.md").write_text(
            "---\ntitle: Page\n---\n\n# Page\n\nSee [[Gone Page]]."
        )
        result = runner.invoke(app, ["wiki", "doctor", "--path", str(wiki_dir)])
        assert result.exit_code == 1
        assert "Gone Page" in result.output


# ---------------------------------------------------------------------------
# Entry-point wrapper (run())
# ---------------------------------------------------------------------------

class TestEntryPoint:
    """Tests for the run() entry-point wrapper."""

    def test_run_version(self) -> None:
        """run() invokes app() and version works through the wrapper."""
        # We can't easily capture stdout from sys.exit in this context,
        # but we verify the function doesn't raise.
        import sys
        from io import StringIO

        old_argv = sys.argv
        old_stdout = sys.stdout
        captured = StringIO()

        try:
            sys.argv = ["ikki", "--version"]
            sys.stdout = captured

            # run() calls app() which raises SystemExit; wrap it.
            try:
                run()
            except SystemExit:
                pass

            output = captured.getvalue()
            assert f"ikki, version {__version__}" in output
        finally:
            sys.argv = old_argv
            sys.stdout = old_stdout
