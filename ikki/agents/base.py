"""Base agent class with @tool decorator, dynamic system prompts, and PydanticAI integration."""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import Any, Callable

from pydantic_ai import Agent, RunContext
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from ikki.config import Config

logger = logging.getLogger(__name__)


@dataclass
class AgentConfig:
    """Configuration for an IKKI agent.

    Attributes:
        name: Human-readable agent identifier.
        model_name: Model name for the OpenAI-compatible LLM endpoint.
        instructions: System instructions that guide the agent's behaviour.
    """

    name: str
    model_name: str
    instructions: str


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
                Defaults to ``config.model_name`` as the model ID with
                the default vLLM URL.
        """
        self.config = config

        # Build OpenAI-compatible model reference
        # The model_id is the model name; provider handles the endpoint URL
        if config_url:
            self._model = OpenAIChatModel(
                config.model_name,
                provider=OpenAIProvider(
                    base_url=config_url,
                    api_key="sk-not-needed",
                ),
            )
        else:
            # Default vLLM endpoint
            self._model = OpenAIChatModel(
                config.model_name,
                provider=OpenAIProvider(
                    base_url=Config.model_url if hasattr(Config, "model_url") else "http://localhost:8000/v1",
                    api_key="sk-not-needed",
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

        Delegates to PydanticAI's ``run_sync`` and returns the output text.

        Args:
            messages: List of message dicts with 'role' and 'content' keys.

        Returns:
            The agent's response text.
        """
        result = self._agent.run_sync(messages)
        return result.output

    def run_stream(
        self,
        messages: list[dict[str, str]],
    ):
        """Run the agent with streaming output.

        Delegates to PydanticAI's ``run_stream_sync`` and yields text
        chunks as they arrive.

        Args:
            messages: List of message dicts with 'role' and 'content' keys.

        Yields:
            Text chunks of the agent's response as they are streamed.
        """
        result = self._agent.run_stream_sync(messages)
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
