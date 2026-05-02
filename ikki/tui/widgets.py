"""Custom widgets for the ikki TUI three-panel layout."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING

from rich.text import Text
from textual.containers import VerticalScroll
from textual.messages import Message
from textual.widget import Widget
from textual.reactive import reactive
from textual.widgets import Input, Markdown, MarkdownViewer

from ikki.tui.conversation_store import ConversationMeta

if TYPE_CHECKING:
    from textual.timer import Timer
    from textual.worker import Worker

logger = logging.getLogger(__name__)


class StatusBar(Widget):
    """Status bar showing agent, model, connection health, and request state.

    Renders:  LLM: OK/KO | agent | model @ url | status

    Lazily imports Config and AgentRegistry in on_mount so the widget
    renders even when those modules are unavailable.

    Connection health:
        - Checked on mount and every 30 seconds via background worker.
        - Green ``[OK]`` when the vLLM endpoint responds to ``/v1/models``.
        - Red ``[KO] reason`` when unreachable (with failure reason).

    Request status (reactive ``connection_status``):
        - "idle"      — initial or between requests
        - "thinking"  — waiting for first token (animated dots)
        - "streaming" — while a response is being generated
        - "error"     — persists after streaming failure
    """

    DEFAULT_CLASSES = "status-bar"

    connection_status: reactive[str] = reactive("idle")
    health_ok: reactive[bool] = reactive(True)
    health_reason: reactive[str] = reactive("")

    # Health check interval in seconds
    HEALTH_CHECK_INTERVAL = 30

    def __init__(self) -> None:
        super().__init__(id="status-bar")
        self._agent_name: str = "—"
        self._model_name: str = "—"
        self._model_url: str = "—"
        self._thinking_start: float = 0
        self._thinking_timer: Timer | None = None
        self._health_worker: Worker | None = None
        self._health_check_timer: Timer | None = None

    def on_mount(self) -> None:
        """Lazy-load Config, AgentRegistry, and run initial health check."""
        # Load config for model/url
        try:
            from ikki.config import Config

            config = Config.load()
            self._model_name = config.model_name
            self._model_url = config.model_url
        except ImportError:
            logger.debug("Config not available for status bar, using defaults")
        except Exception:
            logger.debug("Failed to load config for status bar", exc_info=True)

        # Load agent registry for agent name
        try:
            from ikki.agents.registry import AgentRegistry

            registry = AgentRegistry()
            names = registry.discover() or registry.list()
            if names:
                self._agent_name = names[0]
        except ImportError:
            logger.debug("AgentRegistry not available for status bar")
        except Exception:
            logger.debug("Failed to load agent name for status bar", exc_info=True)

        # Run initial health check in background
        self._run_health_check()

        # Schedule periodic health checks
        self._health_check_timer = self.set_interval(
            self.HEALTH_CHECK_INTERVAL,
            self._run_health_check,
            pause=True,
        )
        self.refresh()

    def on_unmount(self) -> None:
        """Clean up timers and workers."""
        if self._thinking_timer is not None:
            self._thinking_timer.stop()
        if self._health_check_timer is not None:
            self._health_check_timer.stop()
        if self._health_worker is not None and self._health_worker.is_running:
            self._health_worker.cancel()

    def _run_health_check(self) -> None:
        """Run a health check against the vLLM endpoint in a background thread."""
        if self._health_worker is not None and self._health_worker.is_running:
            return  # Already running

        def _check() -> None:
            try:
                from ikki.config import Config
                from ikki.llm.client import vLLMClient

                config = Config.load()
                client = vLLMClient(config)
                status = client.health_check()
                self.app.call_from_thread(self._update_health, status.ok, status.reason)
            except Exception as exc:
                logger.debug("Health check failed: %s", exc)
                self.app.call_from_thread(
                    self._update_health, False, f"Health check error: {exc}"
                )

        self._health_worker = self.run_worker(_check, thread=True)

    def _update_health(self, ok: bool, reason: str) -> None:
        """Update health state from a completed health check (UI thread)."""
        self.health_ok = ok
        self.health_reason = reason
        self.refresh()

    def on_timer(self, timer: Timer) -> None:
        """Refresh the status bar periodically for animated thinking dots."""
        self.refresh()

    def watch_connection_status(self, old: str, new: str) -> None:
        """Start/stop thinking animation when status changes."""
        if new == "thinking":
            self._thinking_start = time.time()
            self._thinking_timer = self.set_interval(
                0.5, self.refresh, pause=True
            )
        elif self._thinking_timer is not None:
            self._thinking_timer.stop()
            self._thinking_timer = None

    def render(self) -> Text:
        """Render status bar: LLM: OK/KO | agent | model @ url | status."""
        # Connection health indicator
        if self.health_ok:
            health_str = "[green]LLM: OK[/]"
        else:
            reason = self.health_reason.replace("[", "\\[").replace("]", "\\]")
            health_str = f"[red]LLM: KO - {reason}[/]"

        # Request status
        if self.connection_status == "streaming":
            status_str = "[green]● streaming[/]"
        elif self.connection_status == "thinking":
            elapsed = time.time() - self._thinking_start
            seconds = int(elapsed)
            dots = "." * ((int(elapsed * 2) % 4))
            status_str = f"[yellow]● thinking{dots} ({seconds}s)[/]"
        elif self.connection_status == "error":
            status_str = "[red]● error[/]"
        else:
            status_str = "[#888888]○ idle[/]"

        parts = f"{health_str} | {self._agent_name} | {self._model_name} @ {self._model_url} | {status_str}"
        return Text.from_markup(parts)


class WikiPageSelected(Message):
    """Posted when the user selects a wiki page from the Sidebar."""

    def __init__(self, path: Path) -> None:
        super().__init__()
        self.path = path


class Sidebar(Widget):
    """Left sidebar panel with Agents section, conversation list, and Wiki navigation.

    Displays a list of available agents from the AgentRegistry, a list of
    conversations with active indicator, and a Wiki section placeholder.
    Uses lazy import so the sidebar renders even if the agents module is
    not yet available.

    Key bindings:
        Ctrl+N — New conversation
        Up/Down — Navigate conversation list
        Enter — Switch to selected conversation
    """

    DEFAULT_CLASSES = "sidebar"

    BINDINGS = [
        ("ctrl+n", "new_conversation", "New"),
        ("up", "prev_conversation", "Up"),
        ("down", "next_conversation", "Down"),
        ("enter", "switch_conversation", "Switch"),
    ]

    can_focus = True

    def __init__(self) -> None:
        super().__init__(id="sidebar")
        self._agent_names: list[str] = []
        self._conversations: list[ConversationMeta] = []
        self._wiki_pages: list[dict] = []  # [{"title": str, "path": Path}]
        self._active_conv_index: int = -1
        self._load_agents()
        self._load_wiki_pages()

    # ------------------------------------------------------------------
    # Loading helpers
    # ------------------------------------------------------------------

    def _load_agents(self) -> None:
        """Load agent names from AgentRegistry via lazy import."""
        try:
            from ikki.agents.registry import AgentRegistry

            registry = AgentRegistry()
            self._agent_names = registry.discover() or registry.list()
        except ImportError:
            # agents module not available yet — show empty list
            logger.debug("AgentRegistry not available, sidebar will show no agents")
            self._agent_names = []
        except Exception:
            logger.debug("Failed to load agents for sidebar", exc_info=True)
            self._agent_names = []

    def _load_wiki_pages(self) -> None:
        """Load wiki page titles from WIKI_DIR via lazy import."""
        try:
            from ikki.chat.context import WIKI_DIR, load_wiki_page
        except ImportError:
            logger.debug("wiki context not available, sidebar will show no wiki pages")
            self._wiki_pages = []
            return

        pages: list[dict] = []
        if WIKI_DIR and WIKI_DIR.is_dir():
            for md_path in sorted(WIKI_DIR.glob("*.md")):
                page = load_wiki_page(md_path)
                if page is not None:
                    pages.append({"title": page["title"], "path": md_path})
        self._wiki_pages = pages

    @property
    def _total_items(self) -> int:
        """Total navigable items (conversations + wiki pages)."""
        return len(self._conversations) + len(self._wiki_pages)

    def refresh_conversations(self) -> None:
        """Refresh the conversation list from the store.

        Gets the store from the app, updates the conversation list,
        syncs the active index to match the current conversation,
        and reloads wiki pages to pick up any new ones.
        """
        from ikki.tui.app import IkkiTUI

        if not isinstance(self.app, IkkiTUI):
            return

        self._conversations = self.app._store.list()

        # Find index matching the active conversation ID
        active_id = getattr(self.app, "_active_conversation_id", None)
        self._active_conv_index = -1
        if active_id:
            for i, conv in enumerate(self._conversations):
                if conv.id == active_id:
                    self._active_conv_index = i
                    break

        # Reload wiki pages on every refresh
        self._load_wiki_pages()

        self.refresh()

    def render(self) -> Text:
        """Render the sidebar content as styled text."""
        from rich.text import Text

        text = Text()

        # Header
        text.append("ikki Agents\n", style="bold #E1FECF")
        text.append("─" * 20 + "\n", style="#E1FECF")

        if self._agent_names:
            for name in self._agent_names:
                text.append(f"  › {name}\n", style="#FFFFFF")
        else:
            text.append("  (no agents)\n", style="dim #888888")

        text.append("\n")
        text.append("Conversations\n", style="bold #E1FECF")
        text.append("─" * 20 + "\n", style="#E1FECF")

        if self._conversations:
            for i, conv in enumerate(self._conversations):
                name = conv.name[:25] if len(conv.name) > 25 else conv.name
                count = conv.message_count
                if i == self._active_conv_index:
                    text.append(f"▸ {name}", style="bold #E1FECF")
                    text.append(f" ({count} messages)\n", style="#E1FECF")
                else:
                    text.append(f"  {name}", style="#FFFFFF")
                    text.append(f" ({count} messages)\n", style="dim #888888")
        else:
            text.append("  (no conversations)\n", style="dim #888888")

        text.append("\n")
        text.append("Wiki\n", style="bold #E1FECF")
        text.append("─" * 20 + "\n", style="#E1FECF")

        if self._wiki_pages:
            num_convs = len(self._conversations)
            for i, page in enumerate(self._wiki_pages):
                idx = num_convs + i
                title = page["title"]
                if len(title) > 22:
                    title = title[:20] + ".."
                if idx == self._active_conv_index:
                    text.append(f"▸ {title}\n", style="bold #E1FECF")
                else:
                    text.append(f"  {title}\n", style="#FFFFFF")
        else:
            text.append("  (no wiki pages)\n", style="dim #888888")

        return text

    # ------------------------------------------------------------------
    # Key bindings — conversation navigation
    # ------------------------------------------------------------------

    def action_new_conversation(self) -> None:
        """Create a new conversation (Ctrl+N)."""
        from ikki.tui.app import IkkiTUI

        if isinstance(self.app, IkkiTUI):
            self.app.new_conversation()

    def action_prev_conversation(self) -> None:
        """Navigate up in the conversation + wiki page list."""
        if not self._total_items:
            return
        if self._active_conv_index > 0:
            self._active_conv_index -= 1
            self.refresh()
        elif self._active_conv_index < 0:
            # No selection yet — select last item
            self._active_conv_index = self._total_items - 1
            self.refresh()

    def action_next_conversation(self) -> None:
        """Navigate down in the conversation + wiki page list."""
        if not self._total_items:
            return
        if self._active_conv_index < self._total_items - 1:
            self._active_conv_index += 1
            self.refresh()

    def action_switch_conversation(self) -> None:
        """Switch to the selected item (Enter).

        If the index is in the conversation range, switch conversation.
        If the index is in the wiki range, post WikiPageSelected to the app.
        Returns focus to the message input after switching.
        """
        if self._active_conv_index < 0:
            return
        from ikki.tui.app import IkkiTUI

        if not isinstance(self.app, IkkiTUI):
            return

        num_convs = len(self._conversations)
        if self._active_conv_index < num_convs:
            # It's a conversation
            conv = self._conversations[self._active_conv_index]
            self.app.switch_conversation(conv.id)
            # Return focus to input
            self.app.call_after_refresh(self.app._focus_message_input)
        else:
            # It's a wiki page
            wiki_idx = self._active_conv_index - num_convs
            if 0 <= wiki_idx < len(self._wiki_pages):
                page = self._wiki_pages[wiki_idx]
                self.post_message(WikiPageSelected(page["path"]))


class Prompt(Markdown):
    """Markdown widget for user (prompt) messages."""

    DEFAULT_CLASSES = "prompt"

    def __init__(self, text: str) -> None:
        super().__init__(text)
        self._is_welcome = text == "ikki — talk to your local LLM"


class Response(Markdown):
    """Markdown widget for assistant (response) messages."""

    DEFAULT_CLASSES = "response"


class ChatPanel(Widget):
    """Center chat panel with VerticalScroll of Markdown widgets.

    Displays conversation history as individual Prompt and Response
    Markdown widgets inside a scrollable container. Provides methods
    for adding messages and streaming assistant responses.
    """

    DEFAULT_CLASSES = "chat-panel"

    def __init__(self) -> None:
        super().__init__(id="chat-panel")

    def compose(self):
        """Yield the scrollable chat log container and welcome message."""
        yield VerticalScroll(id="chat-log")

    def on_mount(self) -> None:
        """Display welcome message on mount."""
        chat_log = self.query_one("#chat-log", VerticalScroll)
        welcome = Prompt("ikki — talk to your local LLM")
        chat_log.mount(welcome)

    def add_user_message(self, text: str) -> Prompt:
        """Create and mount a user prompt message.

        Args:
            text: The user message text.

        Returns:
            The mounted Prompt widget.
        """
        prompt = Prompt(text)
        chat_log = self.query_one("#chat-log", VerticalScroll)
        chat_log.mount(prompt)
        chat_log.scroll_end(animate=False)
        return prompt

    def add_assistant_message(self) -> Response:
        """Create and mount an empty assistant response for streaming.

        Returns:
            The mounted Response widget, ready for `.update()` calls
            during streaming.
        """
        response = Response("")
        chat_log = self.query_one("#chat-log", VerticalScroll)
        chat_log.mount(response)
        chat_log.scroll_end(animate=False)
        return response

    def clear(self) -> None:
        """Reset the chat log and mount a fresh welcome message."""
        chat_log = self.query_one("#chat-log", VerticalScroll)
        # Unmount all children (reverse order for safety)
        for child in reversed(list(chat_log.children)):
            child.remove()
        # Mount welcome message
        welcome = Prompt("ikki — talk to your local LLM")
        chat_log.mount(welcome)

    def restore_history(self, messages: list[dict]) -> None:
        """Restore conversation history from a list of message dicts.

        Clears the chat and re-mounts user/assistant widgets from the
        provided message list, then scrolls to the end.

        Args:
            messages: List of {"role": "user"|"assistant", "content": "..."} dicts.
        """
        self.clear()
        chat_log = self.query_one("#chat-log", VerticalScroll)
        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "")
            if role == "user":
                self.add_user_message(content)
            elif role == "assistant":
                # Directly mount a pre-filled Response (not add_assistant_message
                # which creates an empty one for streaming)
                response = Response(content)
                chat_log.mount(response)
        chat_log.scroll_end(animate=False)


class WikiPanel(Widget):
    """Panel for displaying wiki page content via MarkdownViewer.

    Composes a MarkdownViewer that renders the full markdown body of
    a selected wiki page.
    """

    DEFAULT_CLASSES = "wiki-panel"

    def __init__(self) -> None:
        super().__init__(id="wiki-panel")
        self._viewer: MarkdownViewer | None = None

    def compose(self):
        """Yield the markdown viewer for wiki content."""
        viewer = MarkdownViewer("", id="wiki-viewer")
        self._viewer = viewer
        yield viewer

    def load_page(self, body: str) -> None:
        """Load and render markdown content in the viewer.

        Args:
            body: The full markdown text of the wiki page.
        """
        if self._viewer is not None:
            self._viewer.markdown = body
            # Scroll to top after loading new content
            self._viewer.scroll_y = 0


class InputPanel(Widget):
    """Bottom input panel with message input field.

    Provides a text input for composing messages to the active agent.
    """

    DEFAULT_CLASSES = "input-panel"

    BINDINGS = [("escape", "focus_input", "Focus")]

    def __init__(self) -> None:
        super().__init__(id="input-panel")

    def compose(self):
        """Yield the message input widget."""
        yield Input(
            placeholder="Type a message...",
            id="message-input",
        )

    def action_focus_input(self) -> None:
        """Focus the message input field."""
        self.query_one("#message-input", Input).focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """Handle Enter key submission — forward text to the app."""
        text = event.value.strip()
        if not text:
            return
        # Clear the input immediately
        self.query_one("#message-input", Input).value = ""
        # Delegate to the app for message handling and streaming
        self.app.send_message(text)
