"""Textual TUI application for ikki."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

from textual import work
from textual.app import App, ComposeResult
from textual.containers import Horizontal
from textual.widgets import ContentSwitcher, Footer, Input, Markdown

from ikki.tui.conversation_store import ConversationStore
from ikki.tui.widgets import (
    ChatPanel,
    InputPanel,
    Prompt,
    Response,
    Sidebar,
    StatusBar,
    WikiPanel,
)

if TYPE_CHECKING:
    from textual.worker import Worker
    from ikki.tui.widgets import WikiPageSelected

logger = logging.getLogger(__name__)


class IkkiTUI(App):
    """Textual-based terminal UI for ikki.

    Renders three fixed panels:
    - Sidebar (left): Agent list and Wiki navigation
    - Chat panel (center): Markdown-rendered conversation log
    - Input panel (bottom): Message input field

    Key bindings:
        q — Quit the application
        Escape — Focus the message input field
        Ctrl+N — New conversation
        Up/Down — Navigate sidebar list
        Enter — Select sidebar item
    """

    CSS_PATH = Path(__file__).parent / "theme.tcss"

    BINDINGS = [
        ("q", "quit", "Quit"),
        ("ctrl+c", "quit", "Quit"),
        ("tab", "focus_next", "Tab"),
        ("shift+tab", "focus_prev", "Shift+Tab"),
        ("ctrl+n", "new_conversation", "New"),
        ("up", "sidebar_up", "Up"),
        ("down", "sidebar_down", "Down"),
    ]

    def compose(self) -> ComposeResult:
        """Yield the three-panel layout with status bar and content switcher."""
        from textual.containers import Horizontal
        yield StatusBar()
        yield Horizontal(
            Sidebar(),
            ContentSwitcher(ChatPanel(), WikiPanel(), id="content-switcher"),
            id="content-area",
        )
        yield InputPanel()
        yield Footer()

    def on_mount(self) -> None:
        """Set up initial state on mount.

        Dock layout is handled by TCSS (dock: left / dock: bottom).
        """
        self._streaming_worker: Worker | None = None
        self._active_conversation_id: str | None = None

        # Initialize conversation store with error handling
        try:
            self._store = ConversationStore()
        except Exception:
            logger.error("Failed to initialize ConversationStore", exc_info=True)
            # Create a fallback in-memory store-like object
            self._store = _InMemoryConversationStore()

        # Set initial content switcher to chat panel
        switcher = self.query_one("#content-switcher", ContentSwitcher)
        switcher.current = "chat-panel"

        # Focus input on start (use call_after to ensure widget is ready)
        self.call_after_refresh(self._focus_message_input)
        self.call_after_refresh(self._load_last_conversation)

    def on_key(self, event) -> None:
        """Handle global key bindings.

        Sidebar navigation keys (Up/Down/Enter) work from any focused widget.
        Escape switches from wiki to chat or focuses input.
        """
        if event.key == "escape":
            switcher = self.query_one("#content-switcher", ContentSwitcher)
            if switcher.current == "wiki-panel":
                switcher.current = "chat-panel"
                # Focus message input after switching back to chat
                self.call_after_refresh(self._focus_message_input)
            else:
                # Focus the message input on Escape
                self._focus_message_input()

    def on_content_switched(self, event: ContentSwitcher.Changed) -> None:
        """Focus message input when the chat panel becomes active."""
        if event.switcher.current == "chat-panel":
            self.call_after_refresh(self._focus_message_input)

    def _focus_message_input(self) -> None:
        """Focus the message input field, suppressing errors."""
        try:
            self.query_one("#message-input", Input).focus()
        except Exception:
            pass

    def on_wiki_page_selected(self, event: WikiPageSelected) -> None:
        """Handle wiki page selection from the sidebar.

        Loads the page content and switches the ContentSwitcher to the
        wiki panel. If the page fails to load, the switcher is not
        activated.
        """
        from ikki.chat.context import load_wiki_page

        page = load_wiki_page(event.path)
        if page is None:
            logger.warning("Wiki page failed to load: %s", event.path)
            return

        wiki_panel = self.query_one(WikiPanel)
        wiki_panel.load_page(page["body"])

        # Switch to wiki view
        switcher = self.query_one("#content-switcher", ContentSwitcher)
        switcher.current = "wiki-panel"

    def action_quit(self) -> None:
        """Quit the TUI application."""
        # Save current conversation before quitting
        try:
            self.save_current_conversation()
        except Exception:
            logger.debug("Failed to save on quit", exc_info=True)
        self.exit()

    # ------------------------------------------------------------------
    # Screen-level sidebar navigation actions
    # ------------------------------------------------------------------

    def action_new_conversation(self) -> None:
        """Create a new conversation (Ctrl+N)."""
        self.new_conversation()

    def action_sidebar_up(self) -> None:
        """Navigate up in the sidebar list."""
        try:
            sidebar = self.query_one(Sidebar)
            sidebar.action_prev_conversation()
        except Exception:
            pass

    def action_sidebar_down(self) -> None:
        """Navigate down in the sidebar list."""
        try:
            sidebar = self.query_one(Sidebar)
            sidebar.action_next_conversation()
        except Exception:
            pass

    def action_sidebar_select(self) -> None:
        """Select the current sidebar item (Enter).

        Only fires when the input field is focused (i.e., not when the
        sidebar itself is focused — that's handled by the sidebar's own
        bindings).
        """
        # Check if the message input is focused — if so, delegate to sidebar
        try:
            msg_input = self.query_one("#message-input", Input)
            if msg_input.has_focus:
                try:
                    self.query_one(Sidebar).action_switch_conversation()
                except Exception:
                    pass
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Conversation management
    # ------------------------------------------------------------------

    def _load_last_conversation(self) -> None:
        """Load the most recent conversation on startup, or create a new one."""
        try:
            conversations = self._store.list()
            if conversations:
                # Load the first one (most recent by created_at desc)
                self.switch_conversation(conversations[0].id)
            else:
                self.new_conversation()
        except Exception:
            logger.error("Failed to load last conversation", exc_info=True)
            self.new_conversation()

    def new_conversation(self) -> str:
        """Create a new conversation, clear chat, and refresh sidebar.

        Returns:
            The new conversation ID.
        """
        conv = self._store.create()
        self._active_conversation_id = conv.id
        # Reset UI — but only if there are no real user messages yet.
        # This preserves messages sent before _load_last_conversation fires
        # (race condition: user types before call_after_refresh callback runs)
        chat_panel = self.query_one(ChatPanel)
        if self._chat_has_real_messages(chat_panel):
            # Messages already exist (e.g. user typed before init completed)
            # Don't clear — just link them to this conversation
            pass
        else:
            chat_panel.clear()
        # Refresh sidebar
        try:
            self.query_one(Sidebar).refresh_conversations()
        except Exception:
            pass
        return conv.id

    def switch_conversation(self, conv_id: str) -> None:
        """Switch to an existing conversation by ID.

        Loads the conversation from the store, restores its history
        in the chat panel, and refreshes the sidebar.

        Args:
            conv_id: The conversation identifier to switch to.
        """
        conv = self._store.load(conv_id)
        if conv is None:
            logger.warning("switch_conversation: conversation %s not found", conv_id)
            return

        self._active_conversation_id = conv_id
        chat_panel = self.query_one(ChatPanel)
        chat_panel.restore_history(conv.messages)
        try:
            self.query_one(Sidebar).refresh_conversations()
        except Exception:
            pass

    def save_current_conversation(self) -> None:
        """Persist the current chat-log state to the conversation store.

        Builds the message list from Prompt/Response widgets and saves
        to the store. Skips the welcome message.
        """
        if self._active_conversation_id is None:
            return

        try:
            messages = self._build_save_history()
            self._store.save(self._active_conversation_id, messages)
        except Exception:
            logger.error(
                "Failed to save conversation %s", self._active_conversation_id,
                exc_info=True,
            )
        finally:
            # Refresh sidebar (name may have updated)
            try:
                self.query_one(Sidebar).refresh_conversations()
            except Exception:
                pass

    def _build_save_history(self) -> list[dict[str, str]]:
        """Build message history for saving, excluding the welcome message.

        Iterates over the chat log children and extracts text from
        Prompt (user) and Response (assistant) widgets, skipping the
        welcome message and empty streaming placeholders.

        Returns:
            List of message dicts suitable for store persistence.
        """
        messages: list[dict[str, str]] = []
        chat_panel = self.query_one(ChatPanel)
        chat_log = chat_panel.query_one("#chat-log")

        for child in chat_log.children:
            if isinstance(child, Prompt):
                # Skip welcome message
                if child.source == "ikki — talk to your local LLM":
                    continue
                messages.append({"role": "user", "content": child.source})
            elif isinstance(child, Response):
                # Skip empty responses (streaming placeholder)
                text = child.source.strip()
                if text:
                    messages.append({"role": "assistant", "content": text})
        return messages

    def _chat_has_real_messages(self, chat_panel: ChatPanel) -> bool:
        """Check if the chat log contains real user/assistant messages.

        Returns True if there are messages beyond the welcome prompt.
        Used by new_conversation() to avoid clearing messages the user
        already typed before _load_last_conversation fired.
        """
        chat_log = chat_panel.query_one("#chat-log")
        for child in chat_log.children:
            if isinstance(child, Prompt):
                if child.source != "ikki — talk to your local LLM":
                    return True
            elif isinstance(child, Response):
                if child.source.strip():
                    return True
        return False

    # ------------------------------------------------------------------
    # Message submission and streaming
    # ------------------------------------------------------------------

    def send_message(self, text: str) -> None:
        """Handle a user message submission.

        Adds the user message to the chat, creates an empty assistant
        response widget, and kicks off a background streaming worker.

        Args:
            text: The user message text (already stripped and non-empty).
        """
        # If wiki panel is active, switch back to chat first
        try:
            switcher = self.query_one("#content-switcher", ContentSwitcher)
            if switcher.current == "wiki-panel":
                switcher.current = "chat-panel"
        except Exception:
            pass

        # Cancel any existing streaming worker
        if self._streaming_worker is not None:
            self._streaming_worker.cancel()
            self._streaming_worker = None

        # Add user message to chat
        chat_panel = self.query_one(ChatPanel)
        chat_panel.add_user_message(text)

        # Create empty assistant response widget for streaming with thinking indicator
        response_widget = chat_panel.add_assistant_message()
        # Show thinking indicator immediately
        self.call_after_refresh(lambda: response_widget.update("⠋ "))

        # Build conversation history on UI thread (not worker thread!)
        history = self._build_history()

        # Start streaming worker — @work decorator spawns thread and returns Worker
        self._streaming_worker = self._stream_response(
            history, response_widget
        )

        # Update status bar to thinking (shows animated dots while waiting for first token)
        try:
            status_bar = self.query_one(StatusBar)
            status_bar.connection_status = "thinking"
        except Exception:
            pass

    def _build_history(self) -> list[dict[str, str]]:
        """Build conversation history from Prompt/Response widgets.

        Iterates over the children of the chat log and extracts text
        from each Prompt (user) and Response (assistant) widget.

        Returns:
            List of message dicts: [{"role": "user|assistant", "content": "..."}, ...]
        """
        history: list[dict[str, str]] = []
        chat_panel = self.query_one(ChatPanel)
        chat_log = chat_panel.query_one("#chat-log")

        for child in chat_log.children:
            if isinstance(child, Prompt):
                # Skip welcome message — it's not a real user message
                if child.source == "ikki — talk to your local LLM":
                    continue
                history.append({"role": "user", "content": child.source})
            elif isinstance(child, Response):
                # Skip empty responses (streaming placeholder)
                text = child.source.strip()
                if text:
                    history.append({"role": "assistant", "content": text})
        return history

    @work(thread=True, exit_on_error=False)
    def _stream_response(
        self, history: list[dict[str, str]], response_widget: Response
    ) -> None:
        """Background worker: stream agent response and update UI.

        Runs in a background thread via @work(thread=True).
        All UI updates use call_from_thread() to avoid race conditions.

        Args:
            history: Conversation history built on the UI thread.
            response_widget: The Response widget to update with streamed text.
        """
        try:
            # Lazy import — agents module may not be available
            from ikki.agents.registry import AgentRegistry

            logger.debug("Streaming worker: history has %d messages", len(history))

            # Discover and get the first available agent
            registry = AgentRegistry()
            agent_names = registry.discover()
            if not agent_names:
                self.call_from_thread(
                    response_widget.update, "No agents available. Please configure an agent."
                )
                return

            agent = registry.get(agent_names[0])
            logger.debug("Streaming worker: got agent '%s'", agent_names[0])

            # Stream response chunks
            accumulated: str = ""
            first_token = True
            logger.debug("Streaming worker: starting agent.run_stream")
            for chunk in agent.run_stream(history):
                if first_token:
                    # First token arrived — switch from thinking to streaming
                    self.call_from_thread(self._set_streaming_status)
                    first_token = False
                accumulated += chunk
                self.call_from_thread(
                    response_widget.update, accumulated
                )
            logger.debug("Streaming worker: got %d chars", len(accumulated))

            # Final update to ensure clean state
            self.call_from_thread(response_widget.update, accumulated)

        except Exception as e:
            logger.error("Streaming error: %s", e, exc_info=True)
            error_msg = f"Error: {e}"
            self.call_from_thread(response_widget.update, error_msg)
            # Set error status on the status bar (must be on UI thread)
            self.call_from_thread(self._set_error_status)
        finally:
            # Clear worker reference on completion — must be on UI thread
            self.call_from_thread(self._clear_worker)

    def _set_error_status(self) -> None:
        """Set the status bar to error state (UI thread only)."""
        try:
            status_bar = self.query_one(StatusBar)
            status_bar.connection_status = "error"
        except Exception:
            pass

    def _set_streaming_status(self) -> None:
        """Set the status bar to streaming state (UI thread only)."""
        try:
            status_bar = self.query_one(StatusBar)
            status_bar.connection_status = "streaming"
        except Exception:
            pass

    def _clear_worker(self) -> None:
        """Clear the streaming worker reference and save conversation (UI thread)."""
        self._streaming_worker = None
        # Reset status bar to idle
        try:
            status_bar = self.query_one(StatusBar)
            status_bar.connection_status = "idle"
        except Exception:
            pass
        # Persist after streaming completes
        try:
            self.save_current_conversation()
        except Exception:
            logger.debug("Auto-save failed after streaming", exc_info=True)


# ---------------------------------------------------------------------------
# In-memory fallback store (used when file-based store fails to initialize)
# ---------------------------------------------------------------------------


class _InMemoryConversationStore:
    """Minimal in-memory fallback when ConversationStore cannot initialize.

    Keeps conversations in memory only — no disk persistence.
    Provides the same interface as ConversationStore so the app
    continues to function (just without persistence).
    """

    def __init__(self) -> None:
        self._conversations: dict[str, dict] = {}
        self._order: list[str] = []

    def create(self, first_message: str = ""):
        """Create a new in-memory conversation."""
        import uuid
        from datetime import datetime, timezone

        conv_id = f"mem-{uuid.uuid4().hex[:8]}"
        name = first_message.strip()[:30] if first_message.strip() else "New conversation"
        conv = {
            "id": conv_id,
            "name": name,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "messages": [],
        }
        self._conversations[conv_id] = conv
        self._order.append(conv_id)
        # Return a dict-like object with attributes matching Conversation
        return _ConversationProxy(conv)

    def list(self):
        """List all conversations newest first."""
        result = []
        for conv_id in reversed(self._order):
            conv = self._conversations.get(conv_id)
            if conv:
                result.append(_MetaProxy(conv))
        return result

    def load(self, conv_id: str):
        """Load a conversation by ID."""
        conv = self._conversations.get(conv_id)
        if conv is None:
            return None
        return _ConversationProxy(dict(conv))

    def save(self, conv_id: str, messages: list) -> None:
        """Save messages for a conversation."""
        conv = self._conversations.get(conv_id)
        if conv is None:
            return
        conv["messages"] = messages
        # Derive name from first user message if still default
        if conv.get("name") == "New conversation":
            for msg in messages:
                if isinstance(msg, dict) and msg.get("role") == "user":
                    content = msg.get("content", "").strip()
                    if content:
                        conv["name"] = content[:30]
                    break

    def delete(self, conv_id: str) -> None:
        """Delete a conversation."""
        self._conversations.pop(conv_id, None)
        if conv_id in self._order:
            self._order.remove(conv_id)

    def get_dir(self):
        return None


class _ConversationProxy:
    """Simple object wrapper to make a dict accessible as attributes."""
    __slots__ = ("_data",)

    def __init__(self, data: dict) -> None:
        self._data = data

    def __getattr__(self, name: str):
        return self._data[name]


class _MetaProxy:
    """Simple metadata proxy matching ConversationMeta interface."""
    __slots__ = ("_data",)

    def __init__(self, data: dict) -> None:
        self._data = data

    @property
    def id(self) -> str:
        return self._data["id"]

    @property
    def name(self) -> str:
        return self._data.get("name", "Untitled")

    @property
    def created_at(self) -> str:
        return self._data.get("created_at", "")

    @property
    def message_count(self) -> int:
        msgs = self._data.get("messages", [])
        return len(msgs) if isinstance(msgs, list) else 0
