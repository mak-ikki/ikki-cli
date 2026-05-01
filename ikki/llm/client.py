"""vLLM client using the OpenAI-compatible API."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, AsyncGenerator

import httpx
from openai import APIConnectionError, APIStatusError, OpenAI

from ikki.config import Config

logger = logging.getLogger(__name__)


@dataclass
class HealthStatus:
    """Result of a vLLM endpoint health check.

    Attributes:
        ok: Whether the endpoint is reachable and responsive.
        reason: Human-readable description. Endpoint URL when OK,
            failure description when not.
    """

    ok: bool
    reason: str = ""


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

    def health_check(self) -> HealthStatus:
        """Check if the vLLM endpoint is reachable.

        Performs a lightweight HTTP GET against ``/v1/models`` to verify
        connectivity without triggering model inference.

        Returns:
            A ``HealthStatus`` with ``ok=True`` when reachable, or
            ``ok=False`` with a human-readable reason describing the failure.
        """
        base = self._config.model_url.rstrip("/")
        # Try the standard OpenAI-compatible /v1/models endpoint first
        url = f"{base}/models"
        try:
            with httpx.Client(timeout=5) as client:
                response = client.get(
                    url,
                    headers={
                        "Authorization": f"Bearer {self._config.api_key or 'sk-not-needed'}",
                    },
                )

            if response.status_code == 200:
                return HealthStatus(ok=True, reason=base)
            if response.status_code == 401:
                return HealthStatus(ok=False, reason="Authentication failed (401)")
            if response.status_code == 403:
                return HealthStatus(ok=False, reason="Forbidden (403)")
            if response.status_code >= 500:
                return HealthStatus(ok=False, reason=f"Server error ({response.status_code})")
            # Any other 4xx means the endpoint exists but returned something
            return HealthStatus(ok=False, reason=f"HTTP {response.status_code}")

        except httpx.ConnectError:
            return HealthStatus(
                ok=False,
                reason=f"Cannot connect to {base} — is the server running?",
            )
        except httpx.TimeoutException:
            return HealthStatus(
                ok=False,
                reason=f"Connection timed out to {base}",
            )
        except Exception as exc:
            return HealthStatus(
                ok=False,
                reason=f"Health check failed: {exc}",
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
