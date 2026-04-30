"""Auto-discovery agent registry.

Scans the ``agents/`` directory for Python modules that expose an
``AgentConfig`` instance (named ``config``) and optionally a
``BaseAgent`` instance (named ``agent``) or a factory function
(named ``create_agent``).

Example agent module (agents/aniki.py)::

    from ikki.agents.base import AgentConfig, BaseAgent

    config = AgentConfig(
        name="aniki",
        model_name="microsoft/Warewolf-1.0-7B-001",
        instructions="You are an aniki ...",
    )

    agent = BaseAgent(config)

The registry imports these modules, extracts the config, instantiates
agents, and provides :py:meth:`get` and :py:meth:`list` access.
"""

from __future__ import annotations

import importlib.util
import logging
from pathlib import Path
from typing import TYPE_CHECKING

from ikki.agents.base import AgentConfig, BaseAgent

logger = logging.getLogger(__name__)


class AgentRegistry:
    """Discovers and loads IKKI agents from the ``agents/`` directory.

    Attributes:
        _agents: Mapping of agent name -> BaseAgent instance.
    """

    def __init__(self) -> None:
        self._agents: dict[str, BaseAgent] = {}

    # ------------------------------------------------------------------
    # Discovery
    # ------------------------------------------------------------------

    def discover(self, agents_dir: Path | None = None) -> list[str]:
        """Scan the agents/ directory for modules with AgentConfig.

        Looks for Python modules (excluding ``__init__.py``, ``base.py``,
        and ``registry.py``) that define a ``config`` attribute of type
        :py:class:`~ikki.agents.base.AgentConfig`.  For each discovered
        config it instantiates a :py:class:`~ikki.agents.base.BaseAgent`
        (via the module's ``agent`` attribute, ``create_agent`` factory,
        or by directly constructing ``BaseAgent(config)``).

        Args:
            agents_dir: Override path to scan.  Defaults to the parent
                directory of this module (i.e. ``ikki/agents/``).

        Returns:
            A list of discovered agent names.
        """
        if agents_dir is None:
            agents_dir = Path(__file__).parent

        skipped = {"__init__.py", "base.py", "registry.py"}

        for module_file in sorted(agents_dir.glob("*.py")):
            if module_file.name in skipped:
                continue

            module_name = module_file.stem

            try:
                spec = importlib.util.spec_from_file_location(
                    module_name, module_file
                )
                if spec is None or spec.loader is None:
                    logger.warning(
                        "Could not load spec for %s — skipping", module_file
                    )
                    continue

                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
            except Exception:
                logger.warning(
                    "Failed to import %s — skipping", module_file, exc_info=True
                )
                continue

            # Extract config
            config = getattr(module, "config", None)
            if not isinstance(config, AgentConfig):  # type: ignore[arg-type]
                continue

            # Extract or build agent instance
            agent = getattr(module, "agent", None)
            if agent is None:
                factory = getattr(module, "create_agent", None)
                if factory is not None:
                    agent = factory(config)  # type: ignore[possibly-undefined]
                else:
                    agent = BaseAgent(config)

            if agent is not None and isinstance(agent, BaseAgent):
                self._agents[config.name] = agent
                logger.info("Discovered agent: %s", config.name)

        return list(self._agents.keys())

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def get(self, name: str) -> BaseAgent:
        """Return the agent with the given name.

        Args:
            name: The agent's ``config.name``.

        Returns:
            The :py:class:`~ikki.agents.base.BaseAgent` instance.

        Raises:
            KeyError: If no agent with that name has been discovered.
        """
        if name not in self._agents:
            raise KeyError(
                f"Agent '{name}' not found. "
                f"Available: {list(self._agents.keys())}"
            )
        return self._agents[name]

    def list(self) -> list[str]:
        """Return names of all discovered agents.

        Returns:
            List of agent name strings.
        """
        return list(self._agents.keys())
