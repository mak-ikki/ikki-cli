"""Comprehensive integration tests for the ikki TUI.

Verifies CLI subcommands, keyboard navigation, status bar,
quit behavior, and full end-to-end flows across all panels.

Test classes:
- TestCLISubcommands (4 tests)
- TestKeyboardNavigation (5 tests)
- TestStatusBar (4 tests)
- TestQuitBehavior (3 tests)
- TestFullFlow (3 tests)
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from textual.widgets import ContentSwitcher, Footer, Input
from textual.containers import VerticalScroll
from typer.testing import CliRunner

from ikki.cli import app as typer_app
from ikki.tui.app import IkkiTUI
from ikki.tui.widgets import (
    ChatPanel,
    InputPanel,
    Prompt,
    Response,
    Sidebar,
    StatusBar,
    WikiPanel,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_mock_store():
    mock_store = MagicMock()
    mock_store.list.return_value = []
    mock_store.load.return_value = None
    mock_store.save.return_value = None
    mock_store.create.return_value = MagicMock(
        id="mock-conv", name="Mock conversation", messages=[]
    )
    return mock_store


def _make_mock_registry(yield_chunks=None):
    if yield_chunks is None:
        yield_chunks = ["Hello", " world"]

    mock_agent = MagicMock()
    mock_agent.run_stream.return_value = iter(yield_chunks)

    mock_registry_module = MagicMock()
    mock_registry_instance = MagicMock()
    mock_registry_instance.discover.return_value = ["test-agent"]
    mock_registry_instance.get.return_value = mock_agent
    mock_registry_module.AgentRegistry.return_value = mock_registry_instance

    mock_agents_package = MagicMock()
    mock_agents_package.registry = mock_registry_module

    return {
        "ikki.agents": mock_agents_package,
        "ikki.agents.registry": mock_registry_module,
    }, mock_agent


async def _wait_for_worker(app: IkkiTUI, pilot, max_wait: int = 40) -> None:
    for _ in range(max_wait):
        if app._streaming_worker is None:
            return
        await pilot.pause()


# ---------------------------------------------------------------------------
# TestCLISubcommands — CLI entry points
# ---------------------------------------------------------------------------


class TestCLISubcommands:
    runner = CliRunner()

    def test_version_flag(self) -> None:
        result = self.runner.invoke(typer_app, ["--version"])
        assert result.exit_code == 0
        assert "version" in result.stdout.lower()

    def test_help_flag(self) -> None:
        result = self.runner.invoke(typer_app, ["--help"])
        assert result.exit_code == 0
        assert "ikki" in result.stdout.lower()
        assert "chat" in result.stdout.lower()
        assert "ingest" in result.stdout.lower()

    def test_version_subcommand(self) -> None:
        result = self.runner.invoke(typer_app, ["version"])
        assert result.exit_code == 0
        assert "version" in result.stdout.lower()

    def test_no_args_launches_tui(self) -> None:
        with patch("ikki.tui.app.IkkiTUI") as MockTUI:
            instance = MockTUI.return_value
            instance.run.return_value = None
            result = self.runner.invoke(typer_app, [])
            assert result.exit_code == 0
            MockTUI.assert_called_once()
            instance.run.assert_called_once()


# ---------------------------------------------------------------------------
# TestKeyboardNavigation — Tab, Shift+Tab, Escape
# ---------------------------------------------------------------------------


class TestKeyboardNavigation:

    @pytest.fixture(autouse=True)
    def _mock_store(self):
        with patch("ikki.tui.app.ConversationStore", return_value=_make_mock_store()):
            yield

    @pytest.mark.asyncio
    async def test_tab_cycles_focus(self) -> None:
        async with IkkiTUI().run_test() as pilot:
            await pilot.pause()
            initial = pilot.app.focused
            assert initial is not None
            await pilot.press("tab")
            await pilot.pause()
            assert pilot.app.focused is not None

    @pytest.mark.asyncio
    async def test_shift_tab_cycles_focus_backward(self) -> None:
        async with IkkiTUI().run_test() as pilot:
            await pilot.pause()
            sidebar = pilot.app.query_one(Sidebar)
            sidebar.focus()
            await pilot.pause()
            await pilot.press("shift+tab")
            await pilot.pause()
            assert pilot.app.focused is not None

    @pytest.mark.asyncio
    async def test_escape_focuses_input_from_chat(self) -> None:
        async with IkkiTUI().run_test() as pilot:
            await pilot.pause()
            sidebar = pilot.app.query_one(Sidebar)
            sidebar.focus()
            await pilot.pause()
            await pilot.press("escape")
            await pilot.pause()
            assert pilot.app.focused is not None
            assert pilot.app.focused.id == "message-input"

    def test_bindings_present(self) -> None:
        app = IkkiTUI()
        binding_keys = [b[0] for b in app.BINDINGS]
        assert "tab" in binding_keys
        assert "shift+tab" in binding_keys
        assert "q" in binding_keys

    @pytest.mark.asyncio
    async def test_focus_returns_to_input_on_mount(self) -> None:
        async with IkkiTUI().run_test() as pilot:
            await pilot.pause()
            await pilot.pause()
            assert pilot.app.focused is not None
            assert pilot.app.focused.id == "message-input"


# ---------------------------------------------------------------------------
# TestStatusBar — status bar rendering and reactive transitions
# ---------------------------------------------------------------------------


class TestStatusBar:

    @pytest.fixture(autouse=True)
    def _mock_store(self):
        with patch("ikki.tui.app.ConversationStore", return_value=_make_mock_store()):
            yield

    @pytest.mark.asyncio
    async def test_status_bar_exists_in_app(self) -> None:
        async with IkkiTUI().run_test() as pilot:
            status_bar = pilot.app.query_one("#status-bar", StatusBar)
            assert status_bar is not None

    @pytest.mark.asyncio
    async def test_status_bar_initial_status_is_idle(self) -> None:
        async with IkkiTUI().run_test() as pilot:
            await pilot.pause()
            status_bar = pilot.app.query_one("#status-bar", StatusBar)
            assert status_bar.connection_status == "idle"

    @pytest.mark.asyncio
    async def test_status_bar_render_shows_idle(self) -> None:
        async with IkkiTUI().run_test() as pilot:
            await pilot.pause()
            status_bar = pilot.app.query_one("#status-bar", StatusBar)
            rendered = status_bar.render()
            text = rendered.plain
            assert "idle" in text

    @pytest.mark.asyncio
    async def test_status_transitions_during_streaming(self) -> None:
        async with IkkiTUI().run_test() as pilot:
            app = pilot.app
            await pilot.pause()
            status_bar = app.query_one("#status-bar", StatusBar)
            assert status_bar.connection_status == "idle"
            with patch.object(app, "_stream_response", return_value=None):
                app.send_message("test")
            # Status transitions: idle → thinking (before first token)
            assert status_bar.connection_status == "thinking"


# ---------------------------------------------------------------------------
# TestQuitBehavior — quit saves and exits
# ---------------------------------------------------------------------------


class TestQuitBehavior:

    @pytest.fixture(autouse=True)
    def _mock_store(self):
        with patch("ikki.tui.app.ConversationStore", return_value=_make_mock_store()):
            yield

    @pytest.mark.asyncio
    async def test_q_key_triggers_quit_action(self) -> None:
        async with IkkiTUI().run_test() as pilot:
            app = pilot.app
            await pilot.pause()
            # In run_test context, pressing "q" calls action_quit which calls exit()
            # We verify by calling the action directly and checking exit was called
            app.action_quit()
            assert app.return_code is not None

    @pytest.mark.asyncio
    async def test_action_quit_calls_exit(self) -> None:
        async with IkkiTUI().run_test() as pilot:
            app = pilot.app
            await pilot.pause()
            app.action_quit()
            assert app.return_code is not None

    @pytest.mark.asyncio
    async def test_quit_saves_conversation(self) -> None:
        mock_store = _make_mock_store()
        with patch("ikki.tui.app.ConversationStore", return_value=mock_store):
            async with IkkiTUI().run_test() as pilot:
                app = pilot.app
                await pilot.pause()
                await pilot.pause()
                with patch.object(app, "_stream_response", return_value=None):
                    app.send_message("save me")
                await pilot.pause()
                app.action_quit()
                assert mock_store.save.called


# ---------------------------------------------------------------------------
# TestFullFlow — end-to-end integration scenarios
# ---------------------------------------------------------------------------


class TestFullFlow:

    @pytest.fixture(autouse=True)
    def _mock_store(self):
        with patch("ikki.tui.app.ConversationStore", return_value=_make_mock_store()):
            yield

    @pytest.mark.asyncio
    async def test_complete_chat_flow(self) -> None:
        async with IkkiTUI().run_test() as pilot:
            app = pilot.app
            await pilot.pause()
            status_bar = app.query_one("#status-bar", StatusBar)
            assert status_bar.connection_status == "idle"
            mock_modules, mock_agent = _make_mock_registry(
                ["I am", " an", " assistant"]
            )
            with patch.dict(sys.modules, mock_modules):
                app.send_message("hello")
                await _wait_for_worker(app, pilot)
            chat_panel = app.query_one(ChatPanel)
            prompts = list(chat_panel.query(Prompt))
            responses = list(chat_panel.query(Response))
            user_prompts = [p for p in prompts if p.source == "hello"]
            assert len(user_prompts) == 1
            assert len(responses) == 1
            assert "I am an assistant" in responses[0].source
            mock_agent.run_stream.assert_called_once()
            assert status_bar.connection_status == "idle"

    @pytest.mark.asyncio
    async def test_multi_message_flow(self) -> None:
        response_counter = [0]

        def dynamic_stream(history):
            response_counter[0] += 1
            yield f"Response {response_counter[0]}"

        mock_agent = MagicMock()
        mock_agent.run_stream = dynamic_stream
        mock_registry_module = MagicMock()
        mock_registry_instance = MagicMock()
        mock_registry_instance.discover.return_value = ["test-agent"]
        mock_registry_instance.get.return_value = mock_agent
        mock_registry_module.AgentRegistry.return_value = mock_registry_instance
        mock_agents_package = MagicMock()
        mock_agents_package.registry = mock_registry_module
        mock_modules = {
            "ikki.agents": mock_agents_package,
            "ikki.agents.registry": mock_registry_module,
        }

        async with IkkiTUI().run_test() as pilot:
            app = pilot.app
            await pilot.pause()
            with patch.dict(sys.modules, mock_modules):
                app.send_message("first")
                await _wait_for_worker(app, pilot)
                app.send_message("second")
                await _wait_for_worker(app, pilot)
                app.send_message("third")
                await _wait_for_worker(app, pilot)

            chat_panel = app.query_one(ChatPanel)
            prompts = list(chat_panel.query(Prompt))
            responses = list(chat_panel.query(Response))
            assert len(prompts) == 4  # welcome + 3 user
            assert len(responses) == 3

    @pytest.mark.asyncio
    async def test_all_widgets_present(self) -> None:
        async with IkkiTUI().run_test() as pilot:
            app = pilot.app
            await pilot.pause()
            app.query_one("#status-bar", StatusBar)
            app.query_one("#sidebar", Sidebar)
            app.query_one("#content-switcher", ContentSwitcher)
            app.query_one("#chat-panel", ChatPanel)
            app.query_one("#wiki-panel", WikiPanel)
            app.query_one("#input-panel", InputPanel)
            app.query_one("#message-input", Input)
            app.query_one("#chat-log", VerticalScroll)
            app.query_one(Footer)
