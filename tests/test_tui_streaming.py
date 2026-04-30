"""Streaming integration tests with mocked agent for the ikki TUI.

Tests the full message-submission-to-streaming pipeline by mocking
the AgentRegistry and BaseAgent.run_stream, so no real LLM is needed.
"""

from __future__ import annotations

import sys
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from textual.widgets import Input

from ikki.tui.app import IkkiTUI
from ikki.tui.widgets import ChatPanel, InputPanel, Prompt, Response


def _make_mock_registry(yield_chunks=None):
    """Create mock ikki.agents.registry module with configurable stream chunks.

    Also creates the parent ikki.agents mock so the lazy import chain works.

    Args:
        yield_chunks: List of string chunks the agent should yield.

    Returns:
        Dict of mock modules to patch into sys.modules.
    """
    if yield_chunks is None:
        yield_chunks = ["Hello", " ", "world"]

    mock_agent = MagicMock()
    mock_agent.run_stream.return_value = iter(yield_chunks)

    mock_registry_module = MagicMock()
    mock_registry_instance = MagicMock()
    mock_registry_instance.discover.return_value = ["test-agent"]
    mock_registry_instance.get.return_value = mock_agent
    mock_registry_module.AgentRegistry.return_value = mock_registry_instance

    # Parent module so "from ikki.agents.registry import ..." works
    mock_agents_package = MagicMock()
    mock_agents_package.registry = mock_registry_module

    return {
        "ikki.agents": mock_agents_package,
        "ikki.agents.registry": mock_registry_module,
    }, mock_agent


def _make_mock_store():
    """Create a mock ConversationStore that returns empty state.

    Prevents file-based persistence from leaking state between tests.
    """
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


async def _wait_for_worker(app: IkkiTUI, pilot, max_wait: int = 40) -> None:
    """Wait for the streaming worker to complete.

    Polls app._streaming_worker until it is None (cleared by _clear_worker).
    """
    for _ in range(max_wait):
        if app._streaming_worker is None:
            return
        await pilot.pause()


# ---------------------------------------------------------------------------
# TestStreamingBasic — basic message flow
# ---------------------------------------------------------------------------


class TestStreamingBasic:
    """Verify basic message submission and streaming flow."""

    @pytest.mark.asyncio
    async def test_send_message_streams_response(self) -> None:
        """Submit a message; agent streams chunks; Response widget shows accumulated text."""
        async with IkkiTUI().run_test() as pilot:
            app = pilot.app

            mock_modules, mock_agent = _make_mock_registry(
                ["Hello", " ", "world"]
            )

            with patch.dict(sys.modules, mock_modules):
                app.send_message("hi")
                await _wait_for_worker(app, pilot)

            # Verify agent was called
            mock_agent.run_stream.assert_called_once()

            # Check chat-log contents
            chat_panel = app.query_one(ChatPanel)
            prompts = list(chat_panel.query(Prompt))
            responses = list(chat_panel.query(Response))

            # Welcome prompt + user "hi"
            assert len(prompts) == 2
            # Find the user message
            user_prompts = [p for p in prompts if p.source == "hi"]
            assert len(user_prompts) == 1

            # One response widget
            assert len(responses) == 1
            assert "Hello world" in responses[0].source

    @pytest.mark.asyncio
    async def test_input_cleared_after_submit(self) -> None:
        """Input field is empty after message submission."""
        async with IkkiTUI().run_test() as pilot:
            app = pilot.app

            mock_modules, _ = _make_mock_registry(["ok"])

            with patch.dict(sys.modules, mock_modules):
                # Set input value and submit via the input panel
                input_widget = app.query_one("#message-input", Input)
                input_widget.value = "test message"
                input_panel = app.query_one(InputPanel)
                input_panel.on_input_submitted(
                    type("Event", (), {"value": "test message"})()
                )
                await _wait_for_worker(app, pilot)

            assert input_widget.value == ""

    @pytest.mark.asyncio
    async def test_stream_response_widget_created(self) -> None:
        """send_message creates a Response widget for the assistant message."""
        async with IkkiTUI().run_test() as pilot:
            app = pilot.app

            mock_modules, _ = _make_mock_registry(["yes"])

            with patch.dict(sys.modules, mock_modules):
                app.send_message("are you there?")
                await _wait_for_worker(app, pilot)

            chat_panel = app.query_one(ChatPanel)
            responses = list(chat_panel.query(Response))
            assert len(responses) == 1
            assert "yes" in responses[0].source


# ---------------------------------------------------------------------------
# TestStreamingProgressive — progressive accumulated updates
# ---------------------------------------------------------------------------


class TestStreamingProgressive:
    """Verify that streaming updates accumulate text progressively."""

    @pytest.mark.asyncio
    async def test_accumulated_text_grows(self) -> None:
        """Each chunk is appended; final source contains full text."""
        async with IkkiTUI().run_test() as pilot:
            app = pilot.app
            chat_panel = app.query_one(ChatPanel)

            chunks = ["Once", ",", " upon", " a", " time"]
            mock_modules, _ = _make_mock_registry(chunks)

            # Create response widget before streaming
            response_widget = chat_panel.add_assistant_message()

            with patch.dict(sys.modules, mock_modules):
                app._streaming_worker = app._stream_response("story", response_widget)
                await _wait_for_worker(app, pilot)

            full_text = "".join(chunks)
            assert full_text in response_widget.source

    @pytest.mark.asyncio
    async def test_streaming_updates_are_incremental(self) -> None:
        """Capture intermediate updates to verify incremental accumulation."""
        async with IkkiTUI().run_test() as pilot:
            app = pilot.app
            chat_panel = app.query_one(ChatPanel)
            response_widget = chat_panel.add_assistant_message()

            # Patch Markdown.update to track calls — start capturing only after
            # the widget is mounted (skip the initial empty update from constructor)
            streaming_updates = []
            original_update = Response.update

            def tracked_update(self, text):
                # Only track non-empty updates (streaming content)
                if text.strip():
                    streaming_updates.append(text)
                return original_update(self, text)

            with patch.object(Response, "update", tracked_update):
                chunks = ["Hello", " world"]
                mock_modules, _ = _make_mock_registry(chunks)

                with patch.dict(sys.modules, mock_modules):
                    app._streaming_worker = app._stream_response(
                        "test", response_widget
                    )
                    await _wait_for_worker(app, pilot)

            # We should have multiple streaming updates with accumulating text
            assert len(streaming_updates) >= 2
            # First streaming update should have "Hello"
            assert "Hello" in streaming_updates[0]
            assert "world" not in streaming_updates[0]
            # Last update should have full text
            final = streaming_updates[-1]
            assert "Hello" in final
            assert "world" in final


# ---------------------------------------------------------------------------
# TestStreamingCancellation — cancel on new message
# ---------------------------------------------------------------------------


class TestStreamingCancellation:
    """Verify that a new message cancels an active streaming worker."""

    @pytest.mark.asyncio
    async def test_second_message_cancels_first(self) -> None:
        """Sending a second message while first is streaming cancels the first."""
        async with IkkiTUI().run_test() as pilot:
            app = pilot.app

            # Track how many times run_stream is called
            call_count = [0]

            def slow_stream(history):
                call_count[0] += 1
                # Yield a chunk, then sleep (simulating slow streaming)
                yield "first-response"
                time.sleep(0.5)
                yield "more-text"

            mock_agent = MagicMock()
            mock_agent.run_stream = slow_stream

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

            with patch.dict(sys.modules, mock_modules):
                # Send first message
                app.send_message("first message")
                await pilot.pause()

                # Worker should be active
                assert app._streaming_worker is not None
                worker_1 = app._streaming_worker

                # Send second message — should cancel first
                app.send_message("second message")

                # Wait for workers to settle
                for _ in range(30):
                    await pilot.pause()
                    if app._streaming_worker is None:
                        break

            # First worker should have been cancelled
            assert worker_1.is_cancelled

            # There should be 2 user prompts (plus welcome)
            chat_panel = app.query_one(ChatPanel)
            prompts = list(chat_panel.query(Prompt))
            user_prompts = [
                p for p in prompts
                if p.source in ("first message", "second message")
            ]
            assert len(user_prompts) == 2


# ---------------------------------------------------------------------------
# TestStreamingErrorHandling — agent raises
# ---------------------------------------------------------------------------


class TestStreamingErrorHandling:
    """Verify that agent errors are caught and displayed gracefully."""

    @pytest.mark.asyncio
    async def test_connection_error_shown_in_response(self) -> None:
        """ConnectionError from agent is caught and shown in Response widget."""
        async with IkkiTUI().run_test() as pilot:
            app = pilot.app
            chat_panel = app.query_one(ChatPanel)
            response_widget = chat_panel.add_assistant_message()

            mock_agent = MagicMock()
            mock_agent.run_stream.side_effect = ConnectionError("LLM unavailable")

            mock_registry_module = MagicMock()
            mock_registry_instance = MagicMock()
            mock_registry_instance.discover.return_value = ["test-agent"]
            mock_registry_instance.get.return_value = mock_agent
            mock_registry_module.AgentRegistry.return_value = mock_registry_instance

            mock_agents_package = MagicMock()
            mock_agents_package.registry = mock_registry_module

            with patch.dict(
                sys.modules,
                {
                    "ikki.agents": mock_agents_package,
                    "ikki.agents.registry": mock_registry_module,
                },
            ):
                app._streaming_worker = app._stream_response(
                    "test", response_widget
                )
                await _wait_for_worker(app, pilot)

            assert "Error" in response_widget.source
            assert "LLM unavailable" in response_widget.source

    @pytest.mark.asyncio
    async def test_runtime_error_shown_in_response(self) -> None:
        """RuntimeError from agent is caught and shown in Response widget."""
        async with IkkiTUI().run_test() as pilot:
            app = pilot.app
            chat_panel = app.query_one(ChatPanel)
            response_widget = chat_panel.add_assistant_message()

            mock_agent = MagicMock()
            mock_agent.run_stream.side_effect = RuntimeError("Something broke")

            mock_registry_module = MagicMock()
            mock_registry_instance = MagicMock()
            mock_registry_instance.discover.return_value = ["test-agent"]
            mock_registry_instance.get.return_value = mock_agent
            mock_registry_module.AgentRegistry.return_value = mock_registry_instance

            mock_agents_package = MagicMock()
            mock_agents_package.registry = mock_registry_module

            with patch.dict(
                sys.modules,
                {
                    "ikki.agents": mock_agents_package,
                    "ikki.agents.registry": mock_registry_module,
                },
            ):
                app._streaming_worker = app._stream_response(
                    "test", response_widget
                )
                await _wait_for_worker(app, pilot)

            assert "Error" in response_widget.source
            assert "Something broke" in response_widget.source

    @pytest.mark.asyncio
    async def test_error_does_not_crash_app(self) -> None:
        """Agent error doesn't crash the app; streaming_worker is cleared."""
        async with IkkiTUI().run_test() as pilot:
            app = pilot.app
            chat_panel = app.query_one(ChatPanel)
            response_widget = chat_panel.add_assistant_message()

            mock_agent = MagicMock()
            mock_agent.run_stream.side_effect = RuntimeError("crash test")

            mock_registry_module = MagicMock()
            mock_registry_instance = MagicMock()
            mock_registry_instance.discover.return_value = ["test-agent"]
            mock_registry_instance.get.return_value = mock_agent
            mock_registry_module.AgentRegistry.return_value = mock_registry_instance

            mock_agents_package = MagicMock()
            mock_agents_package.registry = mock_registry_module

            with patch.dict(
                sys.modules,
                {
                    "ikki.agents": mock_agents_package,
                    "ikki.agents.registry": mock_registry_module,
                },
            ):
                app._streaming_worker = app._stream_response(
                    "test", response_widget
                )
                await _wait_for_worker(app, pilot)

            # Worker reference should be cleared after error
            assert app._streaming_worker is None


# ---------------------------------------------------------------------------
# TestMessageHistory — multi-turn history
# ---------------------------------------------------------------------------


class TestMessageHistory:
    """Verify multi-turn conversation history is maintained correctly."""

    @pytest.mark.asyncio
    async def test_multi_turn_chat_log(self) -> None:
        """Two complete exchanges produce correct widgets (plus welcome)."""
        async with IkkiTUI().run_test() as pilot:
            app = pilot.app

            response_num = [0]

            def dynamic_stream(history):
                response_num[0] += 1
                if response_num[0] == 1:
                    yield "response1"
                else:
                    yield "response2"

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

            with patch.dict(sys.modules, mock_modules):
                # First exchange
                app.send_message("msg1")
                await _wait_for_worker(app, pilot)

                # Second exchange
                app.send_message("msg2")
                await _wait_for_worker(app, pilot)

            chat_panel = app.query_one(ChatPanel)
            prompts = list(chat_panel.query(Prompt))
            responses = list(chat_panel.query(Response))

            # Welcome + msg1 + msg2 = 3 prompts
            assert len(prompts) == 3

            # 2 responses
            assert len(responses) == 2

            # Verify content
            assert "response1" in responses[0].source
            assert "response2" in responses[1].source

    @pytest.mark.asyncio
    async def test_history_passed_to_agent(self) -> None:
        """Agent receives conversation history from previous exchanges."""
        async with IkkiTUI().run_test() as pilot:
            app = pilot.app

            histories_received = []

            def capturing_stream(history):
                histories_received.append(list(history))
                yield "reply"

            mock_agent = MagicMock()
            mock_agent.run_stream = capturing_stream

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

            with patch.dict(sys.modules, mock_modules):
                # First message
                app.send_message("hello")
                await _wait_for_worker(app, pilot)

                # Second message
                app.send_message("how are you")
                await _wait_for_worker(app, pilot)

            # First call: history includes welcome message (user)
            assert len(histories_received) == 2
            # Second call should include first exchange in history
            assert len(histories_received[1]) >= 3  # welcome + hello + reply
