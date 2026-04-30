"""Chat command — interactive conversational interface.

Provides an interactive ``ikki chat`` subcommand that reads user input,
injects wiki context, and streams responses from the configured agent.

Usage::

    ikki chat                    # interactive mode (default)
    ikki chat --message "hello"  # single-shot mode
    ikki chat --agent aniki      # select agent (interactive)

The command discovers available agents via :py:class:`~ikki.agents.registry.AgentRegistry`,
defaults to the ``"aniki"`` agent, and handles connection errors gracefully
when the LLM is unavailable.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from ikki.agents.registry import AgentRegistry
from ikki.chat.context import inject_wiki_context

if TYPE_CHECKING:
    from ikki.agents.base import BaseAgent

logger = logging.getLogger(__name__)


class ChatCommand:
    """Interactive chat command backed by a discovered agent.

    Attributes:
        agent: The discovered agent instance to interact with.
    """

    def __init__(self, agent: BaseAgent) -> None:
        """Initialise the chat command with a specific agent.

        Args:
            agent: A :py:class:`~ikki.agents.base.BaseAgent` instance
                that will handle all conversation turns.
        """
        self.agent = agent

    def _build_history(
        self,
        user_message: str,
        history: list[dict[str, str]] | None = None,
    ) -> list[dict[str, str]]:
        """Build the message history for an LLM call with wiki context.

        Starts with the agent's system prompt, appends any previous
        conversation history, adds the user's latest message, then
        injects wiki context as an extra system message.

        Args:
            user_message: The user's latest input.
            history: Optional accumulated conversation history (without the
                system prompt).  If ``None``, starts fresh.

        Returns:
            A list of message dicts in OpenAI format, with wiki context
            injected as the final system message.
        """
        messages: list[dict[str, str]] = [
            {"role": "system", "content": self.agent.system_prompt},
        ]

        if history:
            messages.extend(history)

        messages.append({"role": "user", "content": user_message})

        # Inject wiki context
        messages = inject_wiki_context(messages)
        return messages

    def run(self, message: str | None = None, *, stream: bool = True) -> None:
        """Run the chat command — interactive or single-shot.

        In **interactive mode** (``message`` is ``None``), this method
        enters a loop: it reads user input from ``stdin``, sends the
        accumulated conversation to the agent, displays the response
        (streamed when ``stream=True``), and repeats until the user
        types ``/exit`` or ``/quit``.

        In **single-shot mode** (``message`` is provided), the method
        sends the message to the agent, prints the response (streamed
        when ``stream=True``), and exits.

        Args:
            message: Optional message for single-shot mode.
            stream: If ``True``, stream the response token-by-token.
                Falls back to full-text on ``ConnectionError``.

        Raises:
            ConnectionError: If the LLM endpoint is unreachable.
                Displayed as a user-friendly error message.
            RuntimeError: If the LLM returns a non-200 status.
                Displayed as a user-friendly error message.
        """
        if message is not None:
            # Single-shot mode
            history = self._build_history(message)
            try:
                if stream:
                    typer_echo("\nAniki: ", nl=False)
                    response_parts: list[str] = []
                    for chunk in self.agent.run_stream(history):
                        typer_echo(chunk, nl=False)
                        response_parts.append(chunk)
                    typer_echo()  # trailing newline
                else:
                    response = self.agent.run(history)
                    typer_echo(f"\nAniki: {response}")
            except ConnectionError as exc:
                typer_echo(
                    f"Error: LLM endpoint is unreachable — {exc}",
                    err=True,
                )
                raise SystemExit(1) from exc
            except RuntimeError as exc:
                typer_echo(
                    f"Error: LLM returned an error — {exc}",
                    err=True,
                )
                raise SystemExit(1) from exc
            return

        # Interactive mode
        typer_echo("ikki chat — talk to your local LLM")
        typer_echo("Type /exit or /quit to leave.\n")

        # Conversation history: list of {role, content} dicts
        # Does NOT include the initial system prompt (agent knows it)
        history: list[dict[str, str]] = []

        while True:
            try:
                user_input = input("You: ")
            except (EOFError, KeyboardInterrupt):
                typer_echo("\nBye!")
                break

            user_input = user_input.strip()

            if not user_input:
                continue

            if user_input.lower() in ("/exit", "/quit"):
                typer_echo("\nBye!")
                break

            # Build full history for this turn
            full_history = self._build_history(user_input, history)

            try:
                typer_echo("\nAniki: ", nl=False)
                response_parts: list[str] = []
                for chunk in self.agent.run_stream(full_history):
                    typer_echo(chunk, nl=False)
                    response_parts.append(chunk)
                typer_echo()  # trailing newline

                # Accumulate user input + assistant response in history for next turn
                full_response = "".join(response_parts)
                history.append({"role": "user", "content": user_input})
                history.append({"role": "assistant", "content": full_response})

            except ConnectionError as exc:
                typer_echo(
                    f"\nError: LLM endpoint is unreachable — {exc}",
                    err=True,
                )
            except RuntimeError as exc:
                typer_echo(
                    f"\nError: LLM returned an error — {exc}",
                    err=True,
                )


def typer_echo(text: str = "", *, nl: bool = True, err: bool = False) -> None:
    """Thin wrapper around ``typer.echo`` to avoid importing Typer here.

    Args:
        text: The text to echo.
        nl: If ``False``, suppress the trailing newline.
        err: If ``True``, write to stderr instead of stdout.
    """
    import typer

    typer.echo(text, nl=nl, err=err)


def create_chat_command(
    agent_name: str = "aniki",
) -> ChatCommand:
    """Discover agents and create a :py:class:`ChatCommand` for the given agent.

    This is the factory function used by the CLI subcommand.

    Args:
        agent_name: The name of the agent to use (default: ``"aniki"``).

    Returns:
        A configured :py:class:`ChatCommand` instance.

    Raises:
        SystemExit: If the agent is not found after discovery.
    """
    registry = AgentRegistry()
    discovered = registry.discover()

    if agent_name not in discovered:
        available = ", ".join(sorted(discovered)) if discovered else "(none)"
        typer_echo(
            f"Error: Agent '{agent_name}' not found. Available: {available}",
            err=True,
        )
        raise SystemExit(1)

    agent = registry.get(agent_name)
    return ChatCommand(agent)
