"""Tests for the wiki browser — sidebar discovery, view switching, and integration."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from textual.widgets import ContentSwitcher, MarkdownViewer
from textual.widgets import Input, Markdown

from ikki.tui.app import IkkiTUI
from ikki.tui.widgets import ChatPanel, InputPanel, Prompt, Response, Sidebar, WikiPanel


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


@pytest.fixture
def _wiki_dir_with_pages(tmp_path: Path) -> Path:
    """Create a temporary wiki directory with two sample pages."""
    wiki_dir = tmp_path / "wiki"
    wiki_dir.mkdir()
    (wiki_dir / "Getting Started.md").write_text("# Getting Started\n\nWelcome to ikki.\n")
    (wiki_dir / "API Reference.md").write_text("# API Reference\n\nList of endpoints.\n")
    return wiki_dir


@pytest.fixture
def _wiki_fixture(tmp_path: Path):
    """Create wiki pages and patch WIKI_DIR so Sidebar sees them.

    Yields the wiki Path with the patch already active. The patch must be
    active before IkkiTUI() is instantiated because Sidebar.__init__ calls
    _load_wiki_pages() which does a lazy import of WIKI_DIR.
    """
    wiki_dir = tmp_path / "wiki"
    wiki_dir.mkdir()
    (wiki_dir / "Getting Started.md").write_text("# Getting Started\n\nWelcome to ikki.\n")
    (wiki_dir / "API Reference.md").write_text("# API Reference\n\nList of endpoints.\n")
    with patch("ikki.chat.context.WIKI_DIR", new=wiki_dir):
        yield wiki_dir


@pytest.fixture
def _empty_wiki_fixture(tmp_path: Path):
    """Create an empty wiki directory and patch WIKI_DIR to point there."""
    wiki_dir = tmp_path / "empty_wiki"
    wiki_dir.mkdir()
    with patch("ikki.chat.context.WIKI_DIR", new=wiki_dir):
        yield wiki_dir


# ---------------------------------------------------------------------------
# Wiki page discovery tests
# ---------------------------------------------------------------------------


class TestWikiPageDiscovery:
    """Verify that the sidebar discovers and renders wiki pages."""

    @pytest.mark.asyncio
    async def test_sidebar_loads_wiki_pages(self, _wiki_fixture: Path) -> None:
        """Sidebar renders wiki page titles from WIKI_DIR."""
        async with IkkiTUI().run_test() as pilot:
            await pilot.pause()
            sidebar = pilot.app.query_one("#sidebar", Sidebar)
            rendered = str(sidebar.render())
            assert "Getting Started" in rendered
            assert "API Reference" in rendered

    @pytest.mark.asyncio
    async def test_sidebar_empty_wiki(self, _empty_wiki_fixture: Path) -> None:
        """Sidebar shows '(no wiki pages)' when wiki directory is empty."""
        async with IkkiTUI().run_test() as pilot:
            await pilot.pause()
            sidebar = pilot.app.query_one("#sidebar", Sidebar)
            rendered = str(sidebar.render())
            assert "(no wiki pages)" in rendered

    @pytest.mark.asyncio
    async def test_sidebar_missing_wiki_dir(self) -> None:
        """Sidebar shows '(no wiki pages)' when WIKI_DIR does not exist."""
        nonexistent = Path("/nonexistent/path/to/wiki")
        with patch("ikki.chat.context.WIKI_DIR", new=nonexistent):
            async with IkkiTUI().run_test() as pilot:
                await pilot.pause()
                sidebar = pilot.app.query_one("#sidebar", Sidebar)
                rendered = str(sidebar.render())
                assert "(no wiki pages)" in rendered


# ---------------------------------------------------------------------------
# Wiki view switching tests
# ---------------------------------------------------------------------------


class TestWikiViewSwitching:
    """Verify that selecting a wiki page switches the view and Escape returns to chat."""

    @pytest.mark.asyncio
    async def test_select_wiki_page_switches_view(self, _wiki_fixture: Path) -> None:
        """Pressing Enter on a wiki page switches ContentSwitcher to wiki-panel."""
        async with IkkiTUI().run_test() as pilot:
            await pilot.pause()

            sidebar = pilot.app.query_one("#sidebar", Sidebar)
            sidebar.focus()

            # With 0 conversations + 2 wiki pages, navigate to first wiki item
            sidebar.action_next_conversation()

            # Press Enter to select
            sidebar.action_switch_conversation()
            await pilot.pause()

            switcher = pilot.app.query_one("#content-switcher", ContentSwitcher)
            assert switcher.current == "wiki-panel"

    @pytest.mark.asyncio
    async def test_escape_returns_to_chat(self, _wiki_fixture: Path) -> None:
        """Pressing Escape while on wiki panel returns to chat-panel."""
        async with IkkiTUI().run_test() as pilot:
            await pilot.pause()

            # Manually switch to wiki panel
            switcher = pilot.app.query_one("#content-switcher", ContentSwitcher)
            switcher.current = "wiki-panel"
            await pilot.pause()

            assert switcher.current == "wiki-panel"

            # Press Escape
            await pilot.press("escape")
            await pilot.pause()

            assert switcher.current == "chat-panel"

    @pytest.mark.asyncio
    async def test_wiki_viewer_renders_content(self, _wiki_fixture: Path) -> None:
        """MarkdownViewer inside WikiPanel renders the wiki page body after selection."""
        async with IkkiTUI().run_test() as pilot:
            await pilot.pause()

            sidebar = pilot.app.query_one("#sidebar", Sidebar)
            sidebar.focus()

            # 0 conversations + 2 wiki pages = 2 items
            # action_next from -1 goes to index 0 = "API Reference"
            # (sorted alphabetically: API Reference < Getting Started)
            sidebar.action_next_conversation()

            # Press Enter to select the wiki page
            sidebar.action_switch_conversation()
            await pilot.pause()

            # Find the MarkdownViewer inside WikiPanel
            wiki_panel = pilot.app.query_one(WikiPanel)
            viewer = wiki_panel.query_one("#wiki-viewer", MarkdownViewer)
            assert viewer is not None

            # The viewer should have content (the markdown body)
            markdown_content = viewer.markdown
            assert "API Reference" in markdown_content
            assert "List of endpoints" in markdown_content

    @pytest.mark.asyncio
    async def test_wiki_page_load_failure_does_not_switch(self, _wiki_fixture: Path) -> None:
        """If load_wiki_page returns None, ContentSwitcher stays on chat-panel."""
        async with IkkiTUI().run_test() as pilot:
            await pilot.pause()

            # Sidebar already loaded pages with real WIKI_DIR from fixture.
            # Now mock load_wiki_page at source (ikki.chat.context) to simulate
            # read failure. The handler does "from ikki.chat.context import load_wiki_page"
            # so patching the source module intercepts the lazy import.
            with patch("ikki.chat.context.load_wiki_page", return_value=None):
                sidebar = pilot.app.query_one("#sidebar", Sidebar)
                sidebar.focus()

                sidebar.action_next_conversation()
                sidebar.action_switch_conversation()
                await pilot.pause()

                switcher = pilot.app.query_one("#content-switcher", ContentSwitcher)
                # Should stay on chat-panel since load failed
                assert switcher.current == "chat-panel"


# ---------------------------------------------------------------------------
# Wiki integration tests
# ---------------------------------------------------------------------------


class TestWikiIntegration:
    """Verify unified navigation and chat interoperability with wiki browser."""

    @pytest.mark.asyncio
    async def test_sidebar_navigation_includes_wiki(self, _wiki_fixture: Path) -> None:
        """Up/Down navigation traverses through conversations then wiki pages."""
        async with IkkiTUI().run_test() as pilot:
            await pilot.pause()

            sidebar = pilot.app.query_one("#sidebar", Sidebar)
            sidebar.focus()

            # 0 conversations + 2 wiki pages = 2 total items
            assert sidebar._total_items == 2

            # Navigate down from -1: goes to first item (index 0 = first wiki page)
            sidebar.action_next_conversation()
            assert sidebar._active_conv_index == 0

            # Navigate down again: goes to second item (index 1 = second wiki page)
            sidebar.action_next_conversation()
            assert sidebar._active_conv_index == 1

            # Navigate up — should go back to item 0
            sidebar.action_prev_conversation()
            assert sidebar._active_conv_index == 0

    @pytest.mark.asyncio
    async def test_chat_still_works_after_wiki(self, _wiki_fixture: Path) -> None:
        """After opening wiki and returning to chat, sending a message works."""
        async with IkkiTUI().run_test() as pilot:
            await pilot.pause()

            # Open wiki view via sidebar navigation
            sidebar = pilot.app.query_one("#sidebar", Sidebar)
            sidebar.focus()
            sidebar.action_next_conversation()
            sidebar.action_switch_conversation()
            await pilot.pause()

            switcher = pilot.app.query_one("#content-switcher", ContentSwitcher)
            assert switcher.current == "wiki-panel"

            # Return to chat via Escape
            await pilot.press("escape")
            await pilot.pause()
            assert switcher.current == "chat-panel"

            # Now send a message
            app = pilot.app
            with patch.object(app, "_stream_response", return_value=None):
                app.send_message("Hello after wiki")
            await pilot.pause()

            # Verify chat panel has the user message
            chat_panel = app.query_one(ChatPanel)
            markdown_widgets = list(chat_panel.query(Markdown))
            user_msgs = [
                w for w in markdown_widgets
                if isinstance(w, Prompt) and w.source == "Hello after wiki"
            ]
            assert len(user_msgs) == 1

    @pytest.mark.asyncio
    async def test_send_message_switches_from_wiki_to_chat(self, _wiki_fixture: Path) -> None:
        """Calling send_message while wiki-panel is active switches back to chat-panel."""
        async with IkkiTUI().run_test() as pilot:
            await pilot.pause()

            # Switch to wiki panel via sidebar
            sidebar = pilot.app.query_one("#sidebar", Sidebar)
            sidebar.focus()
            sidebar.action_next_conversation()
            sidebar.action_switch_conversation()
            await pilot.pause()

            switcher = pilot.app.query_one("#content-switcher", ContentSwitcher)
            assert switcher.current == "wiki-panel"

            # Send a message — should auto-switch back to chat
            app = pilot.app
            with patch.object(app, "_stream_response", return_value=None):
                app.send_message("Test message")
            await pilot.pause()

            assert switcher.current == "chat-panel"
