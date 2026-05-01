"""Tests for the vLLM client (ikki/llm/client.py)."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from ikki.config import Config
from ikki.llm.client import vLLMClient


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def config(tmp_path: Path) -> Config:
    """Minimal config pointing at a fake vLLM endpoint."""
    return Config(
        model_url="http://localhost:9000/v1",
        model_name="test-model",
        api_key=None,
    )


# ---------------------------------------------------------------------------
# Helpers to build properly-structured mock OpenAI client
# ---------------------------------------------------------------------------

def _build_mock_openai(
    completions_factory: MagicMock | None = None,
    create_return: MagicMock | None = None,
) -> MagicMock:
    """Construct a mock OpenAI client whose chat.completions.create() behaviour
    is fully controlled.

    Parameters
    ----------
    completions_factory :
        If provided, sets ``mock_client.chat.completions.create`` to this
        callable (useful for streaming which needs an async iterable).
    create_return :
        If ``create_factory`` is not provided, the synchronous object that
        ``chat.completions.create`` should return.
    """
    mock_response = MagicMock()
    if create_return is not None:
        mock_response.choices = [create_return]

    mock_choice = MagicMock()
    mock_message = MagicMock()
    mock_message.content = "Hello from vLLM!"
    mock_choice.message = mock_message
    mock_response.choices = [mock_choice]

    mock_completions = MagicMock()
    mock_completions.create = MagicMock(return_value=mock_response)

    if completions_factory is not None:
        mock_completions.create = completions_factory

    mock_chat = MagicMock()
    mock_chat.completions = mock_completions

    mock_client = MagicMock()
    mock_client.chat = mock_chat
    return mock_client, mock_response, mock_message


# ---------------------------------------------------------------------------
# Happy-path: non-streaming chat()
# ---------------------------------------------------------------------------

def test_chat_returns_text(config: Config) -> None:
    """chat() returns the assistant message content from the response."""
    mock_message = MagicMock()
    mock_message.content = "Hello from vLLM!"

    mock_choice = MagicMock()
    mock_choice.message = mock_message

    mock_response = MagicMock()
    mock_response.choices = [mock_choice]

    mock_completions = MagicMock()
    mock_completions.create = MagicMock(return_value=mock_response)

    mock_chat = MagicMock()
    mock_chat.completions = mock_completions

    mock_client = MagicMock()
    mock_client.chat = mock_chat

    with patch("ikki.llm.client.OpenAI", return_value=mock_client):
        client = vLLMClient(config)
        result = client.chat([{"role": "user", "content": "hi"}])

    assert result == "Hello from vLLM!"
    mock_completions.create.assert_called_once_with(
        model="test-model",
        messages=[{"role": "user", "content": "hi"}],
    )


def test_chat_empty_choices_returns_empty_string(config: Config) -> None:
    """chat() returns '' when the API returns zero choices."""
    mock_completions = MagicMock()
    mock_response = MagicMock()
    mock_response.choices = []
    mock_completions.create = MagicMock(return_value=mock_response)

    mock_chat = MagicMock()
    mock_chat.completions = mock_completions

    mock_client = MagicMock()
    mock_client.chat = mock_chat

    with patch("ikki.llm.client.OpenAI", return_value=mock_client):
        client = vLLMClient(config)
        result = client.chat([{"role": "user", "content": "hi"}])

    assert result == ""


def test_chat_none_message_content_returns_empty_string(config: Config) -> None:
    """chat() returns '' when message.content is None."""
    mock_message = MagicMock()
    mock_message.content = None

    mock_choice = MagicMock()
    mock_choice.message = mock_message

    mock_response = MagicMock()
    mock_response.choices = [mock_choice]

    mock_completions = MagicMock()
    mock_completions.create = MagicMock(return_value=mock_response)

    mock_chat = MagicMock()
    mock_chat.completions = mock_completions

    mock_client = MagicMock()
    mock_client.chat = mock_chat

    with patch("ikki.llm.client.OpenAI", return_value=mock_client):
        client = vLLMClient(config)
        result = client.chat([{"role": "user", "content": "hi"}])

    assert result == ""


# ---------------------------------------------------------------------------
# Error handling: connection error
# ---------------------------------------------------------------------------

def test_chat_connection_error(config: Config) -> None:
    """chat() raises ConnectionError on APIConnectionError."""
    from openai import APIConnectionError

    import httpx

    mock_request = httpx.Request("POST", "http://localhost:9000/v1/chat/completions")

    mock_completions = MagicMock()
    mock_completions.create = MagicMock(
        side_effect=APIConnectionError(message="connection refused", request=mock_request)
    )

    mock_chat = MagicMock()
    mock_chat.completions = mock_completions

    mock_client = MagicMock()
    mock_client.chat = mock_chat

    with patch("ikki.llm.client.OpenAI", return_value=mock_client):
        client = vLLMClient(config)
        with pytest.raises(ConnectionError, match="Failed to connect to vLLM"):
            client.chat([{"role": "user", "content": "hi"}])


# ---------------------------------------------------------------------------
# Error handling: non-200 HTTP error
# ---------------------------------------------------------------------------

def test_chat_http_error(config: Config) -> None:
    """chat() raises RuntimeError on APIStatusError (non-200)."""
    import httpx
    from openai import APIStatusError

    resp = httpx.Response(500, request=httpx.Request("POST", "http://localhost:9000/v1"))
    status_err = APIStatusError(
        "Internal Server Error",
        response=resp,
        body={"error": {"message": "model not found"}},
    )

    mock_completions = MagicMock()
    mock_completions.create = MagicMock(side_effect=status_err)

    mock_chat = MagicMock()
    mock_chat.completions = mock_completions

    mock_client = MagicMock()
    mock_client.chat = mock_chat

    with patch("ikki.llm.client.OpenAI", return_value=mock_client):
        client = vLLMClient(config)
        with pytest.raises(RuntimeError, match="vLLM returned error 500"):
            client.chat([{"role": "user", "content": "hi"}])


# ---------------------------------------------------------------------------
# Streaming: chat_stream()
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_chat_stream_yields_tokens(config: Config) -> None:
    """chat_stream() yields incremental token content from the stream."""
    mock_chunk_1 = MagicMock()
    mock_chunk_1.choices = [MagicMock(delta=MagicMock(content="Hello"))]

    mock_chunk_2 = MagicMock()
    mock_chunk_2.choices = [MagicMock(delta=MagicMock(content=" world"))]

    mock_chunk_3 = MagicMock()
    mock_chunk_3.choices = []  # trailing chunk with no content

    async def async_iter(items: list) -> Any:
        for item in items:
            yield item

    mock_completions = MagicMock()
    mock_completions.create = MagicMock(return_value=async_iter([mock_chunk_1, mock_chunk_2, mock_chunk_3]))

    mock_chat = MagicMock()
    mock_chat.completions = mock_completions

    mock_client = MagicMock()
    mock_client.chat = mock_chat

    with patch("ikki.llm.client.OpenAI", return_value=mock_client):
        client = vLLMClient(config)
        tokens = [t async for t in client.chat_stream([{"role": "user", "content": "hi"}])]

    assert tokens == ["Hello", " world"]


@pytest.mark.asyncio
async def test_chat_stream_empty(config: Config) -> None:
    """chat_stream() yields nothing when all chunks have no content."""
    mock_chunk = MagicMock()
    mock_chunk.choices = []

    async def async_iter(items: list) -> Any:
        for item in items:
            yield item

    mock_completions = MagicMock()
    mock_completions.create = MagicMock(return_value=async_iter([mock_chunk]))

    mock_chat = MagicMock()
    mock_chat.completions = mock_completions

    mock_client = MagicMock()
    mock_client.chat = mock_chat

    with patch("ikki.llm.client.OpenAI", return_value=mock_client):
        client = vLLMClient(config)
        tokens = [t async for t in client.chat_stream([{"role": "user", "content": "hi"}])]

    assert tokens == []


# ---------------------------------------------------------------------------
# Streaming error handling
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_chat_stream_connection_error(config: Config) -> None:
    """chat_stream() raises ConnectionError on APIConnectionError."""
    from openai import APIConnectionError

    import httpx
    from openai import APIConnectionError

    mock_request = httpx.Request("POST", "http://localhost:9000/v1/chat/completions")

    mock_completions = MagicMock()
    mock_completions.create = MagicMock(
        side_effect=APIConnectionError(message="connection refused", request=mock_request)
    )

    mock_chat = MagicMock()
    mock_chat.completions = mock_completions

    mock_client = MagicMock()
    mock_client.chat = mock_chat

    with patch("ikki.llm.client.OpenAI", return_value=mock_client):
        client = vLLMClient(config)
        with pytest.raises(ConnectionError, match="Failed to connect to vLLM"):
            async for _ in client.chat_stream([{"role": "user", "content": "hi"}]):
                pass


# ---------------------------------------------------------------------------
# API key passthrough
# ---------------------------------------------------------------------------

def test_chat_passes_api_key(config: Config) -> None:
    """chat() creates the OpenAI client with the configured api_key."""
    config_with_key = Config(
        model_url="http://localhost:9000/v1",
        model_name="test-model",
        api_key="my-secret-key",
    )

    mock_message = MagicMock()
    mock_message.content = "ok"
    mock_choice = MagicMock()
    mock_choice.message = mock_message
    mock_response = MagicMock()
    mock_response.choices = [mock_choice]

    mock_completions = MagicMock()
    mock_completions.create = MagicMock(return_value=mock_response)
    mock_chat = MagicMock()
    mock_chat.completions = mock_completions
    mock_client_constructor = MagicMock()
    mock_client_constructor.chat = mock_chat

    with patch("ikki.llm.client.OpenAI", return_value=mock_client_constructor) as mock_openai:
        client = vLLMClient(config_with_key)

    mock_openai.assert_called_once()
    call_kwargs = mock_openai.call_args[1]
    assert call_kwargs["base_url"] == "http://localhost:9000/v1"
    assert call_kwargs["api_key"] == "my-secret-key"
    assert call_kwargs["max_retries"] == 0
    assert "timeout" in call_kwargs  # httpx timeout for reasoning models


def test_chat_passes_none_api_key(config: Config) -> None:
    """chat() creates the OpenAI client with a placeholder when api_key is None."""
    mock_message = MagicMock()
    mock_message.content = "ok"
    mock_choice = MagicMock()
    mock_choice.message = mock_message
    mock_response = MagicMock()
    mock_response.choices = [mock_choice]

    mock_completions = MagicMock()
    mock_completions.create = MagicMock(return_value=mock_response)
    mock_chat = MagicMock()
    mock_chat.completions = mock_completions
    mock_client_constructor = MagicMock()
    mock_client_constructor.chat = mock_chat

    with patch("ikki.llm.client.OpenAI", return_value=mock_client_constructor) as mock_openai:
        client = vLLMClient(config)

    mock_openai.assert_called_once()
    call_kwargs = mock_openai.call_args[1]
    assert call_kwargs["base_url"] == "http://localhost:9000/v1"
    assert call_kwargs["api_key"] == "sk-not-needed"
    assert call_kwargs["max_retries"] == 0
    assert "timeout" in call_kwargs  # httpx timeout for reasoning models


# ---------------------------------------------------------------------------
# Integration test (skip when vLLM is not available)
# ---------------------------------------------------------------------------

@pytest.mark.integration
def test_chat_integration(config: Config) -> None:
    """Integration test: call real vLLM endpoint if reachable, otherwise skip."""
    import socket

    # Quick port probe to see if vLLM is listening on the configured port
    parsed = config.model_url
    if not parsed.startswith("http://"):
        pytest.skip("Unexpected model_url format for integration test")

    host = parsed.replace("http://", "").split("/")[0].split(":")[0]
    port_str = parsed.replace("http://", "").split("/")[0].split(":")
    port = int(port_str[1]) if len(port_str) > 1 else 8000

    try:
        sock = socket.create_connection((host, port), timeout=2)
        sock.close()
    except OSError:
        pytest.skip(f"vLLM not reachable at {config.model_url}")

    # vLLM is reachable — attempt a real completion
    client = vLLMClient(config)
    result = client.chat([{"role": "user", "content": "Say hello."}])
    assert isinstance(result, str)
    assert len(result) > 0


# ---------------------------------------------------------------------------
# Health check: health_check()
# ---------------------------------------------------------------------------

def test_health_check_ok(config: Config) -> None:
    """health_check() returns ok=True when /v1/models returns 200."""
    import httpx

    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 200

    mock_client_cls = MagicMock()
    mock_ctx = MagicMock()
    mock_ctx.__enter__ = MagicMock(return_value=mock_client_cls)
    mock_ctx.__exit__ = MagicMock(return_value=False)
    mock_client_cls.get = MagicMock(return_value=mock_response)

    with patch("ikki.llm.client.httpx.Client", return_value=mock_ctx):
        client = vLLMClient(config)
        status = client.health_check()

    assert status.ok is True
    assert "localhost:9000/v1" in status.reason
    mock_client_cls.get.assert_called_once()
    assert "/models" in mock_client_cls.get.call_args[0][0]


def test_health_check_401(config: Config) -> None:
    """health_check() returns ok=False on 401 authentication failure."""
    import httpx

    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 401

    mock_client_cls = MagicMock()
    mock_ctx = MagicMock()
    mock_ctx.__enter__ = MagicMock(return_value=mock_client_cls)
    mock_ctx.__exit__ = MagicMock(return_value=False)
    mock_client_cls.get = MagicMock(return_value=mock_response)

    with patch("ikki.llm.client.httpx.Client", return_value=mock_ctx):
        client = vLLMClient(config)
        status = client.health_check()

    assert status.ok is False
    assert "Authentication" in status.reason


def test_health_check_403(config: Config) -> None:
    """health_check() returns ok=False on 403 forbidden."""
    import httpx

    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 403

    mock_client_cls = MagicMock()
    mock_ctx = MagicMock()
    mock_ctx.__enter__ = MagicMock(return_value=mock_client_cls)
    mock_ctx.__exit__ = MagicMock(return_value=False)
    mock_client_cls.get = MagicMock(return_value=mock_response)

    with patch("ikki.llm.client.httpx.Client", return_value=mock_ctx):
        client = vLLMClient(config)
        status = client.health_check()

    assert status.ok is False
    assert "Forbidden" in status.reason


def test_health_check_500(config: Config) -> None:
    """health_check() returns ok=False on 500 server error."""
    import httpx

    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 500

    mock_client_cls = MagicMock()
    mock_ctx = MagicMock()
    mock_ctx.__enter__ = MagicMock(return_value=mock_client_cls)
    mock_ctx.__exit__ = MagicMock(return_value=False)
    mock_client_cls.get = MagicMock(return_value=mock_response)

    with patch("ikki.llm.client.httpx.Client", return_value=mock_ctx):
        client = vLLMClient(config)
        status = client.health_check()

    assert status.ok is False
    assert "Server error" in status.reason


def test_health_check_connect_error(config: Config) -> None:
    """health_check() returns ok=False when the server is unreachable."""
    import httpx

    mock_client_cls = MagicMock()
    mock_ctx = MagicMock()
    mock_ctx.__enter__ = MagicMock(return_value=mock_client_cls)
    mock_ctx.__exit__ = MagicMock(return_value=False)
    mock_client_cls.get = MagicMock(side_effect=httpx.ConnectError("refused"))

    with patch("ikki.llm.client.httpx.Client", return_value=mock_ctx):
        client = vLLMClient(config)
        status = client.health_check()

    assert status.ok is False
    assert "Cannot connect" in status.reason


def test_health_check_timeout(config: Config) -> None:
    """health_check() returns ok=False on connection timeout."""
    import httpx

    mock_client_cls = MagicMock()
    mock_ctx = MagicMock()
    mock_ctx.__enter__ = MagicMock(return_value=mock_client_cls)
    mock_ctx.__exit__ = MagicMock(return_value=False)
    mock_client_cls.get = MagicMock(side_effect=httpx.TimeoutException("timed out"))

    with patch("ikki.llm.client.httpx.Client", return_value=mock_ctx):
        client = vLLMClient(config)
        status = client.health_check()

    assert status.ok is False
    assert "timed out" in status.reason


def test_health_check_includes_authorization_header(config: Config) -> None:
    """health_check() sends the Bearer token when api_key is configured."""
    import httpx

    config_with_key = Config(
        model_url="http://localhost:9000/v1",
        model_name="test-model",
        api_key="my-secret-key",
    )

    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 200

    mock_client_cls = MagicMock()
    mock_ctx = MagicMock()
    mock_ctx.__enter__ = MagicMock(return_value=mock_client_cls)
    mock_ctx.__exit__ = MagicMock(return_value=False)
    mock_client_cls.get = MagicMock(return_value=mock_response)

    with patch("ikki.llm.client.httpx.Client", return_value=mock_ctx):
        client = vLLMClient(config_with_key)
        client.health_check()

    call_kwargs = mock_client_cls.get.call_args[1]
    assert call_kwargs["headers"]["Authorization"] == "Bearer my-secret-key"
