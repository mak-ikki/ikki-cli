"""Integration tests for conversation management in the ikki TUI.

Covers new conversation creation, switching, save/restore, persistence,
sidebar rendering, and keyboard navigation.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from textual.widgets import Input

from ikki.tui.app import IkkiTUI, _InMemoryConversationStore
from ikki.tui.conversation_store import ConversationStore
from ikki.tui.widgets import ChatPanel, InputPanel, Prompt, Response, Sidebar


def _make_mock_registry(yield_chunks=None):
    """Create mock ikki.agents.registry module with configurable stream chunks."""
    if yield_chunks is None:
        yield_chunks = ["Hello", " ", "world"]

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
    """Wait for the streaming worker to complete."""
    for _ in range(max_wait):
        if app._streaming_worker is None:
            return
        await pilot.pause()


# ---------------------------------------------------------------------------
# TestNewConversation
# ---------------------------------------------------------------------------


class TestNewConversation:
    """Verify new conversation creation creates store entries and clears chat."""

    @pytest.mark.asyncio
    async def test_new_conversation_creates_store_entry(self, tmp_path: Path) -> None:
        """new_conversation() creates an entry in the ConversationStore."""
        store = ConversationStore(base_dir=tmp_path / "conversations")

        with patch("ikki.tui.app.ConversationStore", return_value=store):
            async with IkkiTUI().run_test() as pilot:
                app = pilot.app
                await pilot.pause()
                await pilot.pause()

                conv_id = app.new_conversation()
                assert conv_id is not None
                assert app._active_conversation_id == conv_id

                conversations = store.list()
                assert len(conversations) >= 1
                ids = [c.id for c in conversations]
                assert conv_id in ids

    @pytest.mark.asyncio
    async def test_new_conversation_clears_chat(self, tmp_path: Path) -> None:
        """new_conversation() clears the chat panel (only welcome message remains)."""
        store = ConversationStore(base_dir=tmp_path / "conversations")

        with patch("ikki.tui.app.ConversationStore", return_value=store):
            async with IkkiTUI().run_test() as pilot:
                app = pilot.app
                await pilot.pause()
                await pilot.pause()
                await pilot.pause()

                chat_panel = app.query_one(ChatPanel)

                # Call new_conversation() — it should clear the chat
                # (the _chat_has_real_messages guard prevents clearing only when
                # there are real user/assistant messages beyond the welcome)
                conv_id = app.new_conversation()
                assert conv_id is not None

                # Wait for any pending operations
                await pilot.pause()

                # Verify: chat should only contain welcome (no real user messages
                # were added, so clear() ran)
                prompts = list(chat_panel.query(Prompt))
                responses = list(chat_panel.query(Response))

                # All prompts should be welcome messages
                welcome_count = sum(1 for p in prompts if p.source == "ikki — talk to your local LLM")
                assert welcome_count == len(prompts), \
                    f"Expected all prompts to be welcome, got sources: {[p.source for p in prompts]}"
                assert len(responses) == 0


# ---------------------------------------------------------------------------
# TestSwitchConversation
# ---------------------------------------------------------------------------


class TestSwitchConversation:
    """Verify conversation switching restores history and updates sidebar."""

    @pytest.mark.asyncio
    async def test_switch_conversation_restores_history(self, tmp_path: Path) -> None:
        """Switching to a conversation restores its message history in the chat panel."""
        store = ConversationStore(base_dir=tmp_path / "conversations")

        with patch("ikki.tui.app.ConversationStore", return_value=store):
            async with IkkiTUI().run_test() as pilot:
                app = pilot.app
                await pilot.pause()
                await pilot.pause()
                await pilot.pause()

                # Create a conversation with messages AFTER mount
                target_conv = store.create("Target conversation")
                store.save(target_conv.id, [
                    {"role": "user", "content": "Hello"},
                    {"role": "assistant", "content": "Hi there!"},
                    {"role": "user", "content": "How are you?"},
                ])

                # Switch to it
                app.switch_conversation(target_conv.id)
                await pilot.pause()

                chat_panel = app.query_one(ChatPanel)
                prompts = list(chat_panel.query(Prompt))
                responses = list(chat_panel.query(Response))

                user_prompts = [p for p in prompts if p.source != "ikki — talk to your local LLM"]
                assert len(user_prompts) == 2
                assert user_prompts[0].source == "Hello"
                assert user_prompts[1].source == "How are you?"
                assert len(responses) == 1
                assert "Hi there!" in responses[0].source

    @pytest.mark.asyncio
    async def test_switch_to_nonexistent_does_not_crash(self, tmp_path: Path) -> None:
        """Switching to a non-existent conversation ID does not crash."""
        store = ConversationStore(base_dir=tmp_path / "conversations")

        with patch("ikki.tui.app.ConversationStore", return_value=store):
            async with IkkiTUI().run_test() as pilot:
                app = pilot.app
                await pilot.pause()
                await pilot.pause()

                app.switch_conversation("conv-00000000-0000")


# ---------------------------------------------------------------------------
# TestSaveAndPersistence
# ---------------------------------------------------------------------------


class TestSaveAndPersistence:
    """Verify conversation save, restore, and persistence across restarts."""

    @pytest.mark.asyncio
    async def test_save_after_streaming(self, tmp_path: Path) -> None:
        """After streaming completes, the store has saved messages."""
        store = ConversationStore(base_dir=tmp_path / "conversations")

        with patch("ikki.tui.app.ConversationStore", return_value=store):
            async with IkkiTUI().run_test() as pilot:
                app = pilot.app
                await pilot.pause()
                await pilot.pause()

                mock_modules, _ = _make_mock_registry(["Response chunk"])

                with patch.dict(sys.modules, mock_modules):
                    app.send_message("test message")
                    await _wait_for_worker(app, pilot)

                conversations = store.list()
                assert len(conversations) >= 1
                conv_id = app._active_conversation_id
                loaded = store.load(conv_id)
                assert loaded is not None
                assert len(loaded.messages) >= 2
                assert loaded.messages[0]["role"] == "user"
                assert loaded.messages[0]["content"] == "test message"

    @pytest.mark.asyncio
    async def test_load_last_on_mount(self, tmp_path: Path) -> None:
        """TUI loads the most recent conversation on mount."""
        store = ConversationStore(base_dir=tmp_path / "conversations")

        conv = store.create("Pre-existing conversation")
        store.save(conv.id, [
            {"role": "user", "content": "Earlier message"},
            {"role": "assistant", "content": "Earlier response"},
        ])

        with patch("ikki.tui.app.ConversationStore", return_value=store):
            async with IkkiTUI().run_test() as pilot:
                app = pilot.app
                await pilot.pause()
                await pilot.pause()
                await pilot.pause()

                assert app._active_conversation_id == conv.id

                chat_panel = app.query_one(ChatPanel)
                prompts = list(chat_panel.query(Prompt))
                user_prompts = [p for p in prompts if p.source != "ikki — talk to your local LLM"]
                assert len(user_prompts) == 1
                assert user_prompts[0].source == "Earlier message"

    @pytest.mark.asyncio
    async def test_empty_store_creates_default(self, tmp_path: Path) -> None:
        """When the store is empty, TUI creates a default conversation on mount."""
        store = ConversationStore(base_dir=tmp_path / "conversations")

        with patch("ikki.tui.app.ConversationStore", return_value=store):
            async with IkkiTUI().run_test() as pilot:
                app = pilot.app
                await pilot.pause()
                await pilot.pause()
                await pilot.pause()

                assert app._active_conversation_id is not None
                assert len(store.list()) >= 1

    @pytest.mark.asyncio
    async def test_conversation_survives_restart(self, tmp_path: Path) -> None:
        """Conversation messages survive creating a new TUI instance."""
        store_dir = tmp_path / "conversations"

        store1 = ConversationStore(base_dir=store_dir)
        with patch("ikki.tui.app.ConversationStore", return_value=store1):
            async with IkkiTUI().run_test() as pilot:
                app = pilot.app
                await pilot.pause()
                await pilot.pause()

                mock_modules, _ = _make_mock_registry(["Persistent response"])

                with patch.dict(sys.modules, mock_modules):
                    app.send_message("persistent message")
                    await _wait_for_worker(app, pilot)

                conv_id = app._active_conversation_id

        store2 = ConversationStore(base_dir=store_dir)
        with patch("ikki.tui.app.ConversationStore", return_value=store2):
            async with IkkiTUI().run_test() as pilot:
                app = pilot.app
                await pilot.pause()
                await pilot.pause()
                await pilot.pause()

                assert app._active_conversation_id == conv_id

                chat_panel = app.query_one(ChatPanel)
                prompts = list(chat_panel.query(Prompt))
                user_prompts = [p for p in prompts if p.source != "ikki — talk to your local LLM"]
                assert len(user_prompts) >= 1
                assert user_prompts[0].source == "persistent message"


# ---------------------------------------------------------------------------
# TestSidebarRendering
# ---------------------------------------------------------------------------


class TestSidebarRendering:
    """Verify sidebar renders conversation list with active indicator."""

    @pytest.mark.asyncio
    async def test_sidebar_shows_conversations(self, tmp_path: Path) -> None:
        """Sidebar render includes 'Conversations' section with entries."""
        store = ConversationStore(base_dir=tmp_path / "conversations")

        conv1 = store.create("First conversation")
        store.save(conv1.id, [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}])
        conv2 = store.create("Second conversation")
        store.save(conv2.id, [{"role": "user", "content": "Question"}])

        with patch("ikki.tui.app.ConversationStore", return_value=store):
            async with IkkiTUI().run_test() as pilot:
                app = pilot.app
                await pilot.pause()
                await pilot.pause()

                sidebar = app.query_one(Sidebar)
                sidebar.refresh_conversations()
                rendered = sidebar.render()
                text = rendered.plain

                assert "Conversations" in text
                assert "First conversation" in text
                assert "Second conversation" in text
                assert "2 messages" in text
                assert "1 messages" in text

    @pytest.mark.asyncio
    async def test_sidebar_active_indicator(self, tmp_path: Path) -> None:
        """Active conversation has indicator in sidebar."""
        store = ConversationStore(base_dir=tmp_path / "conversations")

        conv1 = store.create("Active conv")
        store.save(conv1.id, [{"role": "user", "content": "test"}])
        conv2 = store.create("Other conv")

        with patch("ikki.tui.app.ConversationStore", return_value=store):
            async with IkkiTUI().run_test() as pilot:
                app = pilot.app
                await pilot.pause()
                await pilot.pause()

                app._active_conversation_id = conv2.id
                sidebar = app.query_one(Sidebar)
                sidebar.refresh_conversations()

                rendered = sidebar.render()
                text = rendered.plain
                assert "▸ " in text

    @pytest.mark.asyncio
    async def test_sidebar_no_conversations(self, tmp_path: Path) -> None:
        """Sidebar shows '(no conversations)' when list is empty."""
        store = ConversationStore(base_dir=tmp_path / "empty")

        with patch("ikki.tui.app.ConversationStore", return_value=store):
            async with IkkiTUI().run_test() as pilot:
                app = pilot.app
                await pilot.pause()

                sidebar = app.query_one(Sidebar)
                sidebar._conversations = []
                sidebar._active_conv_index = -1
                rendered = sidebar.render()
                text = rendered.plain

                assert "(no conversations)" in text


# ---------------------------------------------------------------------------
# TestKeyboardNavigation
# ---------------------------------------------------------------------------


class TestKeyboardNavigation:
    """Verify keyboard navigation of conversation list in sidebar."""

    @pytest.mark.asyncio
    async def test_ctrl_n_creates_new_conversation(self, tmp_path: Path) -> None:
        """Ctrl+N in sidebar creates a new conversation."""
        store = ConversationStore(base_dir=tmp_path / "conversations")

        with patch("ikki.tui.app.ConversationStore", return_value=store):
            async with IkkiTUI().run_test() as pilot:
                app = pilot.app
                await pilot.pause()
                await pilot.pause()

                initial_count = len(store.list())

                sidebar = app.query_one(Sidebar)
                sidebar.focus()

                await pilot.press("ctrl+n")
                await pilot.pause()

                assert len(store.list()) >= initial_count + 1

    @pytest.mark.asyncio
    async def test_empty_list_arrow_keys_noop(self, tmp_path: Path) -> None:
        """Arrow keys are no-ops when conversation list is empty."""
        store = ConversationStore(base_dir=tmp_path / "empty")

        with patch("ikki.tui.app.ConversationStore", return_value=store):
            async with IkkiTUI().run_test() as pilot:
                app = pilot.app
                await pilot.pause()

                sidebar = app.query_one(Sidebar)
                sidebar.focus()
                sidebar._conversations = []
                sidebar._active_conv_index = -1

                await pilot.press("up")
                await pilot.pause()
                await pilot.press("down")
                await pilot.pause()

                assert sidebar._active_conv_index == -1

    @pytest.mark.asyncio
    async def test_enter_no_selection_noop(self, tmp_path: Path) -> None:
        """Enter with no selection is a no-op."""
        store = ConversationStore(base_dir=tmp_path / "conversations")
        store.create("Test")

        with patch("ikki.tui.app.ConversationStore", return_value=store):
            async with IkkiTUI().run_test() as pilot:
                app = pilot.app
                await pilot.pause()
                await pilot.pause()

                sidebar = app.query_one(Sidebar)
                sidebar.focus()
                sidebar._active_conv_index = -1

                initial_active = app._active_conversation_id

                await pilot.press("enter")
                await pilot.pause()

                assert app._active_conversation_id == initial_active
