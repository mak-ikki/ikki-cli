"""vLLM client using the OpenAI-compatible API."""

from __future__ import annotations

import logging
from typing import Any, AsyncGenerator

import httpx
from openai import APIConnectionError, APIStatusError, OpenAI

from ikki.config import Config

logger = logging.getLogger(__name__)


class vLLMClient:
    """Client for vLLM chat completions via the OpenAI-compatible API.

    Args:
        config: Configuration instance with model_url, model_name, and api_key.
    """

    def __init__(self, config: Config) -> None:
        self._config = config
        # Reasoning models (e.g. Qwen3.6) spend significant time generating
        # chain-of-thought before producing content. The OpenAI SDK defaults
        # to a 10s read timeout which is far too short — use 120s to allow
        # the model to complete reasoning + content.
        self._client = OpenAI(
            base_url=config.model_url,
            api_key=config.api_key if config.api_key else "sk-not-needed",
            max_retries=0,
            timeout=httpx.Timeout(
                connect=10,
                read=120,
                write=60,
                pool=10,
            ),
        )

    def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        """Send a chat completion request and return the assistant reply.

        Args:
            messages: List of message dicts conforming to the OpenAI
                chat-completions format (e.g. ``[{"role": "user", "content": "hi"}]``).
            **kwargs: Additional kwargs forwarded to
                :meth:`openai.resources.chat.completions.Completions.create`.

        Returns:
            The assistant's reply text.

        Raises:
            ConnectionError: If the server is unreachable.
            RuntimeError: On non-200 HTTP errors from vLLM.
        """
        try:
            response = self._client.chat.completions.create(
                model=self._config.model_name,
                messages=messages,
                **kwargs,
            )
            if not response.choices:
                return ""
            return response.choices[0].message.content or ""
        except APIConnectionError as exc:
            raise ConnectionError(
                f"Failed to connect to vLLM at {self._config.model_url}: {exc}"
            ) from exc
        except APIStatusError as exc:
            raise RuntimeError(
                f"vLLM returned error {exc.status_code}: {exc.message}"
            ) from exc

    async def chat_stream(
        self, messages: list[dict[str, Any]], **kwargs: Any
    ) -> AsyncGenerator[str, None]:
        """Send a streaming chat completion request, yielding tokens.

        Args:
            messages: List of message dicts conforming to the OpenAI
                chat-completions format.
            **kwargs: Additional kwargs forwarded to
                :meth:`openai.resources.chat.completions.Completions.create`.

        Yields:
            Incremental token strings as they arrive from vLLM.

        Raises:
            ConnectionError: If the server is unreachable.
            RuntimeError: On non-200 HTTP errors from vLLM.
        """
        try:
            stream = self._client.chat.completions.create(
                model=self._config.model_name,
                messages=messages,
                stream=True,
                **kwargs,
            )
            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except APIConnectionError as exc:
            raise ConnectionError(
                f"Failed to connect to vLLM at {self._config.model_url}: {exc}"
            ) from exc
        except APIStatusError as exc:
            raise RuntimeError(
                f"vLLM returned error {exc.status_code}: {exc.message}"
            ) from exc
