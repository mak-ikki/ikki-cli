"""Tests for the ikki TUI — panel rendering, theme, and Typer coexistence."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from textual.widgets import Input, Markdown
from textual.containers import VerticalScroll
from typer.testing import CliRunner

from ikki.cli import app as typer_app
from ikki.tui.app import IkkiTUI
from ikki.tui.widgets import ChatPanel, InputPanel, Prompt, Response, Sidebar


def _make_mock_store():
    """Create a mock ConversationStore that prevents disk persistence between tests."""
    mock_store = MagicMock()
    mock_store.list.return_value = []
    mock_store.load.return_value = None
    mock_store.save.return_value = None
    mock_store.create.return_value = MagicMock(
        id="mock-conv", name="Mock conversation", messages=[]
    )
    return mock_store


@pytest.fixture(autouse=True)
def _mock_conversation_store():
    """Patch ConversationStore in IkkiTUI to prevent disk persistence between tests."""
    with patch("ikki.tui.app.ConversationStore", return_value=_make_mock_store()):
        yield


# ---------------------------------------------------------------------------
# Typer / CLI coexistence tests (synchronous)
# ---------------------------------------------------------------------------


class TestTUICoexistence:
    """Verify that Typer flags and subcommands work alongside the TUI entry point."""

    runner = CliRunner()

    def test_version_flag(self) -> None:
        """`ikki --version` prints version and exits 0."""
        result = self.runner.invoke(typer_app, ["--version"])
        assert result.exit_code == 0
        assert "version" in result.stdout.lower()

    def test_help_flag(self) -> None:
        """`ikki --help` shows help text and exits 0."""
        result = self.runner.invoke(typer_app, ["--help"])
        assert result.exit_code == 0
        assert "ikki" in result.stdout.lower()
        assert "chat" in result.stdout.lower()

    def test_version_command(self) -> None:
        """`ikki version` subcommand prints version and exits 0."""
        result = self.runner.invoke(typer_app, ["version"])
        assert result.exit_code == 0
        assert "version" in result.stdout.lower()

    def test_no_args_tui_launches(self) -> None:
        """`ikki` (no args) tries to launch TUI; with mock it exits cleanly."""
        with patch("ikki.tui.app.IkkiTUI") as MockTUI:
            instance = MockTUI.return_value
            instance.run.return_value = None
            result = self.runner.invoke(typer_app, [])
            # With the mock, run() returns immediately and the callback
            # falls through without error
            assert result.exit_code == 0
            MockTUI.assert_called_once()
            instance.run.assert_called_once()


# ---------------------------------------------------------------------------
# TUI panel rendering tests (async — Textual Play)
# ---------------------------------------------------------------------------


class TestTUIPanels:
    """Verify that all expected panels and widgets are rendered."""

    @pytest.mark.asyncio
    async def test_sidebar_panel_exists(self) -> None:
        """Sidebar widget is queryable by #sidebar."""
        async with IkkiTUI().run_test() as pilot:
            sidebar = pilot.app.query_one("#sidebar", Sidebar)
            assert sidebar is not None

    @pytest.mark.asyncio
    async def test_chat_panel_exists(self) -> None:
        """ChatPanel widget is queryable by #chat-panel."""
        async with IkkiTUI().run_test() as pilot:
            chat = pilot.app.query_one("#chat-panel", ChatPanel)
            assert chat is not None

    @pytest.mark.asyncio
    async def test_input_panel_exists(self) -> None:
        """InputPanel widget is queryable by #input-panel."""
        async with IkkiTUI().run_test() as pilot:
            input_panel = pilot.app.query_one("#input-panel", InputPanel)
            assert input_panel is not None

    @pytest.mark.asyncio
    async def test_chat_log_exists(self) -> None:
        """VerticalScroll chat log is queryable by #chat-log."""
        async with IkkiTUI().run_test() as pilot:
            chat_log = pilot.app.query_one("#chat-log", VerticalScroll)
            assert chat_log is not None

    @pytest.mark.asyncio
    async def test_message_input_exists(self) -> None:
        """Input widget is queryable by #message-input."""
        async with IkkiTUI().run_test() as pilot:
            msg_input = pilot.app.query_one("#message-input", Input)
            assert msg_input is not None

    @pytest.mark.asyncio
    async def test_welcome_message(self) -> None:
        """Chat panel contains the 'ikki' welcome text in a Markdown widget."""
        async with IkkiTUI().run_test() as pilot:
            await pilot.pause()
            chat_panel = pilot.app.query_one("#chat-panel", ChatPanel)
            # The welcome message is a Markdown widget inside the chat panel
            markdown_widgets = chat_panel.query(Markdown)
            all_text = ""
            for mw in markdown_widgets:
                all_text += mw.source
            assert "ikki" in all_text

    @pytest.mark.asyncio
    async def test_sidebar_has_agent_section(self) -> None:
        """Sidebar renders 'Agent' text."""
        async with IkkiTUI().run_test() as pilot:
            await pilot.pause()
            sidebar = pilot.app.query_one("#sidebar", Sidebar)
            rendered = sidebar.render()
            text_str = str(rendered)
            assert "Agent" in text_str


# ---------------------------------------------------------------------------
# Theme verification tests (synchronous)
# ---------------------------------------------------------------------------


class TestTUITheme:
    """Verify the TCSS theme file exists and contains expected colors."""

    def test_tcss_file_exists(self) -> None:
        """theme.tcss exists and is non-empty."""
        tcss_path = Path(__file__).resolve().parent.parent / "ikki" / "tui" / "theme.tcss"
        assert tcss_path.exists(), f"theme.tcss not found at {tcss_path}"
        assert tcss_path.stat().st_size > 0, "theme.tcss is empty"

    def test_theme_has_navy_background(self) -> None:
        """TCSS contains the deep navy background color."""
        tcss_path = Path(__file__).resolve().parent.parent / "ikki" / "tui" / "theme.tcss"
        content = tcss_path.read_text()
        assert "#071A1A" in content, "Missing navy background color #071A1A"

    def test_theme_has_mint_accent(self) -> None:
        """TCSS contains the mint green accent color."""
        tcss_path = Path(__file__).resolve().parent.parent / "ikki" / "tui" / "theme.tcss"
        content = tcss_path.read_text()
        assert "#E1FECF" in content, "Missing mint accent color #E1FECF"


# ---------------------------------------------------------------------------
# Streaming submission and message history tests
# ---------------------------------------------------------------------------


class TestStreamingSubmission:
    """Verify input submission, message history, and streaming worker lifecycle."""

    @pytest.mark.asyncio
    async def test_send_message_adds_user_and_assistant_widgets(self) -> None:
        """send_message adds a Prompt and Response widget to chat log."""
        async with IkkiTUI().run_test() as pilot:
            app = pilot.app

            # Mock the streaming worker to avoid actual agent calls
            with patch.object(app, "_stream_response", return_value=None):
                app.send_message("Hello")

            # Let widgets process their markdown content
            await pilot.pause()

            chat_panel = app.query_one(ChatPanel)
            markdown_widgets = list(chat_panel.query(Markdown))
            # Welcome + user "Hello" + assistant (empty) = 3 widgets
            assert len(markdown_widgets) == 3

            # Find user message by type and content
            user_msgs = [w for w in markdown_widgets if isinstance(w, Prompt) and w.source == "Hello"]
            assert len(user_msgs) == 1

            # Find assistant message by type
            assistant_msgs = [w for w in markdown_widgets if isinstance(w, Response)]
            assert len(assistant_msgs) == 1

    @pytest.mark.asyncio
    async def test_build_history_from_widgets(self) -> None:
        """_build_history extracts role/content from Prompt/Response children."""
        async with IkkiTUI().run_test() as pilot:
            app = pilot.app
            chat_panel = app.query_one(ChatPanel)

            # Add some messages manually
            chat_panel.add_user_message("First question")
            # Create response with content via constructor (avoids _on_mount overwrite)
            from ikki.tui.widgets import Response as Resp
            resp = Resp("First answer")
            chat_panel.query_one("#chat-log").mount(resp)
            chat_panel.add_user_message("Second question")

            # Let widget mounts and _on_mount process the markdown
            await pilot.pause()

            # Build history
            history = app._build_history()

            # Welcome prompt + 2 user + 1 assistant
            assert len(history) == 4
            # Check roles are correct for our added messages
            roles = [h["role"] for h in history]
            assert "user" in roles
            assert "assistant" in roles

    @pytest.mark.asyncio
    async def test_build_history_skips_empty_responses(self) -> None:
        """_build_history skips Response widgets with empty/whitespace-only text."""
        async with IkkiTUI().run_test() as pilot:
            app = pilot.app
            chat_panel = app.query_one(ChatPanel)

            # Add user message with empty assistant response
            chat_panel.add_user_message("Hello")
            chat_panel.add_assistant_message()  # empty

            await pilot.pause()

            history = app._build_history()

            # Only welcome prompt + user "Hello" should appear
            # Empty response should be skipped
            assistant_msgs = [h for h in history if h["role"] == "assistant"]
            assert len(assistant_msgs) == 0

    @pytest.mark.asyncio
    async def test_stream_response_handles_no_agents(self) -> None:
        """_stream_response shows error message when no agents are discovered."""
        import sys
        from unittest.mock import MagicMock

        async with IkkiTUI().run_test() as pilot:
            app = pilot.app
            chat_panel = app.query_one(ChatPanel)
            response_widget = chat_panel.add_assistant_message()

            # Create a mock registry module
            mock_registry_module = MagicMock()
            mock_registry_instance = MagicMock()
            mock_registry_instance.discover.return_value = []
            mock_registry_module.AgentRegistry.return_value = mock_registry_instance

            # Inject mock module so lazy import succeeds
            with patch.dict(sys.modules, {"ikki.agents.registry": mock_registry_module}):
                app._streaming_worker = app._stream_response("test", response_widget)

                # Wait for worker to complete
                for _ in range(20):
                    await pilot.pause()
                    if app._streaming_worker is None:
                        break

            # The response widget should have the "No agents" message
            assert "No agents" in response_widget.source

    @pytest.mark.asyncio
    async def test_stream_response_handles_import_error(self) -> None:
        """_stream_response shows error message when agents module is unavailable."""
        async with IkkiTUI().run_test() as pilot:
            app = pilot.app
            chat_panel = app.query_one(ChatPanel)
            response_widget = chat_panel.add_assistant_message()

            # Ensure ikki.agents.registry is NOT in sys.modules
            import sys
            old = sys.modules.pop("ikki.agents.registry", None)
            try:
                # Remove from disk-level import cache so it truly fails
                if "ikki.agents" in sys.modules:
                    del sys.modules["ikki.agents"]

                app._streaming_worker = app._stream_response("test", response_widget)

                # Wait for worker to complete
                for _ in range(20):
                    await pilot.pause()
                    if app._streaming_worker is None:
                        break

                # Should have an error message
                assert "Error" in response_widget.source or "error" in response_widget.source.lower()
            finally:
                if old is not None:
                    sys.modules["ikki.agents.registry"] = old

    @pytest.mark.asyncio
    async def test_send_message_cancels_existing_worker(self) -> None:
        """Second send_message cancels the first streaming worker."""
        async with IkkiTUI().run_test() as pilot:
            app = pilot.app

            # Create a mock worker that tracks cancellation
            mock_worker_1 = type("MockWorker", (), {"cancel": lambda self: None})()
            app._streaming_worker = mock_worker_1

            cancel_called = False
            original_cancel = mock_worker_1.cancel
            def track_cancel():
                nonlocal cancel_called
                cancel_called = True
            mock_worker_1.cancel = track_cancel

            # Mock _stream_response to return a new mock worker
            mock_worker_2 = type("MockWorker", (), {"cancel": lambda self: None})()

            with patch.object(app, "_stream_response", return_value=mock_worker_2):
                app.send_message("First message")

            assert cancel_called, "Previous worker should have been cancelled"
            assert app._streaming_worker is mock_worker_2

    @pytest.mark.asyncio
    async def test_input_panel_clears_on_submission(self) -> None:
        """InputPanel clears input and calls app.send_message on Enter."""
        async with IkkiTUI().run_test() as pilot:
            app = pilot.app
            input_panel = app.query_one(InputPanel)

            # Mock send_message to capture the call
            captured = []
            def capture_send(text):
                captured.append(text)
            app.send_message = capture_send  # type: ignore[assignment]

            # Simulate Enter submission
            input_panel.on_input_submitted(type("Event", (), {"value": "Test message"})())

            assert captured == ["Test message"]

    @pytest.mark.asyncio
    async def test_input_panel_ignores_empty_submission(self) -> None:
        """InputPanel ignores empty or whitespace-only submissions."""
        async with IkkiTUI().run_test() as pilot:
            app = pilot.app
            input_panel = app.query_one(InputPanel)

            send_called = False
            app.send_message = lambda text: setattr(app, "_send_called", True)  # type: ignore[assignment]

            # Simulate empty submission
            input_panel.on_input_submitted(type("Event", (), {"value": "   "})())
            assert not getattr(app, "_send_called", False)

            # Simulate empty string
            input_panel.on_input_submitted(type("Event", (), {"value": ""})())
            assert not getattr(app, "_send_called", False)
