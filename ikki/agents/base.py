"""Base agent class with @tool decorator, dynamic system prompts, and PydanticAI integration."""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import Any, Callable

import httpx
from pydantic_ai import Agent, RunContext
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.settings import ModelSettings

from ikki.config import Config

logger = logging.getLogger(__name__)


@dataclass
class AgentConfig:
    """Configuration for an IKKI agent.

    Attributes:
        name: Human-readable agent identifier.
        instructions: System instructions that guide the agent's behaviour.
        model_name: Model name for the OpenAI-compatible LLM endpoint.
            Falls back to the app Config default when ``None``.
    """

    name: str
    instructions: str
    model_name: str | None = None


class BaseAgent:
    """Base class for IKKI agents backed by PydanticAI.

    Provides a ``@tool`` decorator for registering tool functions, a
    ``@system_prompt`` decorator for dynamic prompts via ``RunContext``,
    and a ``run()`` method that delegates to the underlying PydanticAI
    agent.

    Example:
        .. code-block:: python

            agent = BaseAgent(
                config=AgentConfig(
                    name="Aniki",
                    model_name="microsoft/Warewolf-1.0-7B-001",
                    instructions="You are an aniki — a big-brotherly mentor.",
                ),
                config_url="http://localhost:8000/v1",
            )

            @agent.tool_plain
            def greet(name: str) -> str:
                \"\"\"Greet a user by name.\"\"\"
                return f"What's up, {name}!"

            result = agent.run([{"role": "user", "content": "Say hi"}])
            print(result.output)
    """

    def __init__(
        self,
        config: AgentConfig,
        config_url: str | None = None,
    ) -> None:
        """Initialise the agent.

        Args:
            config: Agent configuration with name, model, and instructions.
            config_url: Optional OpenAI-compatible API base URL.
                Defaults to loading from the app Config.
        """
        self.config = config

        # Resolve the endpoint URL: explicit > app config > default
        if config_url is not None:
            endpoint_url = config_url
        else:
            try:
                app_config = Config.load()
                endpoint_url = app_config.model_url
            except Exception:
                endpoint_url = "http://localhost:8000/v1"

        # Resolve the model name: agent config > app config > default
        try:
            app_config = Config.load()
            model_name = config.model_name or app_config.model_name
        except Exception:
            model_name = config.model_name

        # Build OpenAI-compatible model reference.
        # Reasoning models spend significant time generating chain-of-thought
        # before producing content — use a generous read timeout (100s).
        self._model = OpenAIChatModel(
            model_name,
            provider=OpenAIProvider(
                base_url=endpoint_url,
                api_key="sk-not-needed",
                http_client=httpx.AsyncClient(
                    timeout=httpx.Timeout(
                        connect=10,
                        read=100,
                        write=60,
                        pool=10,
                    ),
                ),
            ),
        )

        # Create the underlying PydanticAI agent
        self._agent: Agent = Agent(
            self._model,
            instructions=config.instructions,
        )

    @property
    def system_prompt(self) -> str:
        """The agent's compiled system prompt.

        Combines the static instructions from configuration with any
        dynamic prompts added via ``@agent.system_prompt`` decorators.

        Returns:
            The system prompt string.
        """
        return self.config.instructions

    def run(self, messages: list[dict[str, str]]) -> str:
        """Run the agent with the given message history.

        Builds a single prompt from conversation history and delegates
        to PydanticAI's ``run_sync``.

        Args:
            messages: List of message dicts with 'role' and 'content' keys.

        Returns:
            The agent's response text.
        """
        prompt_lines: list[str] = []
        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "")
            if role == "user":
                prompt_lines.append("User: " + content)
            elif role == "assistant":
                prompt_lines.append("Assistant: " + content)
        prompt = "\n\n".join(prompt_lines)

        # Use model_settings to handle reasoning models:
        # - max_tokens=8192 gives the model enough budget for reasoning + content
        # - thinking='low' keeps chain-of-thought brief so content arrives faster
        result = self._agent.run_sync(
            prompt,
            model_settings=ModelSettings(max_tokens=8192, thinking="low"),
        )
        return result.output

    def run_stream(
        self,
        messages: list[dict[str, str]],
    ):
        """Run the agent with streaming output.

        Builds a single prompt from conversation history (PydanticAI
        expects a prompt string, not a message list for streaming),
        delegates to ``run_stream_sync``, and yields text chunks.

        Args:
            messages: List of message dicts with 'role' and 'content' keys.

        Yields:
            Text chunks of the agent's response as they are streamed.
        """
        # Build a single prompt from conversation history.
        # PydanticAI's run_stream_sync takes a prompt, not message lists.
        prompt_lines: list[str] = []
        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "")
            if role == "user":
                prompt_lines.append("User: " + content)
            elif role == "assistant":
                prompt_lines.append("Assistant: " + content)
        prompt = "\n\n".join(prompt_lines)

        # Use model_settings to handle reasoning models:
        # - max_tokens=8192 gives the model enough budget for reasoning + content
        # - thinking='low' keeps chain-of-thought brief so content arrives faster
        result = self._agent.run_stream_sync(
            prompt,
            model_settings=ModelSettings(max_tokens=8192, thinking="low"),
        )
        for chunk in result.stream_text(delta=True):
            yield chunk

    def tool_plain(self, func):
        """Register a tool function that takes no RunContext.

        Use as a decorator:

        .. code-block:: python

            @agent.tool_plain
            def compute(x: int) -> int:
                return x * 2

        Args:
            func: The tool function to register.

        Returns:
            The original function (unchanged).
        """
        decorated = self._agent.tool_plain(func)
        return decorated

    def tool(self, func):
        """Register a tool function that receives a ``RunContext``.

        Use as a decorator:

        .. code-block:: python

            @agent.tool
            def compute(ctx, x: int) -> int:
                return x * ctx.deps.multiplier

        Args:
            func: The tool function accepting ``RunContext`` as the
                first parameter.

        Returns:
            The original function (unchanged).
        """
        decorated = self._agent.tool(func)
        return decorated

    def system_prompt_decorator(self, func: Callable[..., str]) -> Callable[..., str]:
        """Register a dynamic system prompt function.

        Use as a decorator:

        .. code-block:: python

            @agent.system_prompt_decorator
            def add_date(ctx: RunContext) -> str:
                return "Today's date is " + str(datetime.date.today())

        Args:
            func: A function returning a prompt string (optionally taking
                ``RunContext``).

        Returns:
            The original function (unchanged).
        """
        decorated = self._agent.system_prompt(func)
        return decorated
