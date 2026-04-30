"""Conversation persistence store — JSON file-based CRUD for chat conversations."""

from __future__ import annotations

import json
import logging
import os
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class Conversation:
    """A single conversation with its full message history."""

    id: str
    name: str
    created_at: str  # ISO 8601
    messages: list[dict[str, str]] = field(default_factory=list)


@dataclass
class ConversationMeta:
    """Lightweight metadata for listing conversations without loading messages."""

    id: str
    name: str
    created_at: str  # ISO 8601
    message_count: int


class ConversationStore:
    """File-based conversation persistence.

    Each conversation is stored as a single JSON file under a base
    directory (default: `<project-root>/.ikki/conversations/`).

    File format:
        {
            "id": "conv-20250101-120000-abcd",
            "name": "My conversation",
            "created_at": "2025-01-01T12:00:00+00:00",
            "messages": [{"role": "user", "content": "..."}, ...]
        }
    """

    def __init__(self, base_dir: Path | None = None) -> None:
        if base_dir is None:
            # Project root = ikki/tui/conversation_store.py → parent.parent.parent
            project_root = Path(__file__).resolve().parent.parent.parent
            base_dir = project_root / ".ikki" / "conversations"
        self._base_dir = base_dir
        self._base_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    def create(self, first_message: str = "") -> Conversation:
        """Create a new conversation and persist it.

        Args:
            first_message: Optional first user message used to derive the name.

        Returns:
            The newly created Conversation.
        """
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        random_suffix = uuid.uuid4().hex[:4]
        conv_id = f"conv-{timestamp}-{random_suffix}"

        if first_message.strip():
            name = first_message.strip()[:30]
        else:
            name = "New conversation"

        created_at = datetime.now(timezone.utc).isoformat()

        conversation = Conversation(
            id=conv_id,
            name=name,
            created_at=created_at,
            messages=[],
        )

        # Persist immediately
        self._write_json(conv_id, asdict(conversation))
        return conversation

    def list(self) -> list[ConversationMeta]:
        """List all conversations sorted by created_at descending.

        Returns:
            List of ConversationMeta, newest first.
        """
        conversations: list[ConversationMeta] = []
        json_files = sorted(
            self._base_dir.glob("*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )

        for json_file in json_files:
            try:
                data = self._read_json(json_file)
                if not isinstance(data, dict) or "id" not in data:
                    continue
                messages = data.get("messages", [])
                conversations.append(
                    ConversationMeta(
                        id=data["id"],
                        name=data.get("name", "Untitled"),
                        created_at=data.get("created_at", ""),
                        message_count=len(messages) if isinstance(messages, list) else 0,
                    )
                )
            except (json.JSONDecodeError, KeyError, OSError) as e:
                logger.warning(
                    "Skipping invalid conversation file %s: %s", json_file.name, e
                )
                continue

        # Sort by created_at descending (ISO 8601 strings sort lexicographically)
        conversations.sort(key=lambda c: c.created_at, reverse=True)
        return conversations

    def load(self, conv_id: str) -> Conversation | None:
        """Load a conversation by ID.

        Args:
            conv_id: The conversation identifier.

        Returns:
            The Conversation if found, None otherwise.
        """
        json_path = self._base_dir / f"{conv_id}.json"
        if not json_path.exists():
            return None

        try:
            data = self._read_json(json_path)
        except (json.JSONDecodeError, OSError) as e:
            logger.error("Failed to load conversation %s: %s", conv_id, e)
            return None

        if not isinstance(data, dict):
            logger.error("Invalid conversation data for %s", conv_id)
            return None

        return Conversation(
            id=data["id"],
            name=data.get("name", "Untitled"),
            created_at=data.get("created_at", ""),
            messages=data.get("messages", []),
        )

    def save(self, conv_id: str, messages: list[dict]) -> None:
        """Save messages for a conversation, updating metadata.

        If the conversation name is still "New conversation" and there is
        a first user message, the name is updated to the first 30 chars
        of that message.

        Args:
            conv_id: The conversation identifier.
            messages: Updated message list.
        """
        json_path = self._base_dir / f"{conv_id}.json"

        if not json_path.exists():
            logger.warning("Save called for non-existent conversation %s", conv_id)
            # Write anyway — this handles the case where create() wasn't called
            self._write_json(conv_id, {
                "id": conv_id,
                "name": "New conversation",
                "created_at": datetime.now(timezone.utc).isoformat(),
                "messages": messages,
            })
            return

        try:
            data = self._read_json(json_path)
        except (json.JSONDecodeError, OSError) as e:
            logger.error("Failed to read conversation %s for save: %s", conv_id, e)
            return

        data["messages"] = messages

        # Derive name from first user message if still default
        if data.get("name") == "New conversation":
            for msg in messages:
                if isinstance(msg, dict) and msg.get("role") == "user":
                    content = msg.get("content", "").strip()
                    if content:
                        data["name"] = content[:30]
                    break

        self._write_json(conv_id, data)

    def delete(self, conv_id: str) -> None:
        """Delete a conversation file. No-op if not found.

        Args:
            conv_id: The conversation identifier.
        """
        json_path = self._base_dir / f"{conv_id}.json"
        if json_path.exists():
            try:
                json_path.unlink()
            except OSError as e:
                logger.error("Failed to delete conversation %s: %s", conv_id, e)

    def get_dir(self) -> Path:
        """Return the conversations directory path."""
        return self._base_dir

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _read_json(self, path: Path) -> Any:
        """Read and parse a JSON file."""
        text = path.read_text(encoding="utf-8")
        return json.loads(text)

    def _write_json(self, conv_id: str, data: dict) -> None:
        """Write data as formatted JSON to the conversation file."""
        json_path = self._base_dir / f"{conv_id}.json"
        try:
            json_path.write_text(
                json.dumps(data, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        except OSError as e:
            logger.error("Failed to write conversation %s: %s", conv_id, e)
            raise
