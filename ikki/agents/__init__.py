"""Extensible agent framework with registry, dynamic system prompts, and decorator-based tools."""

from ikki.agents.base import AgentConfig, BaseAgent
from ikki.agents.registry import AgentRegistry

__all__ = ["AgentConfig", "BaseAgent", "AgentRegistry"]
