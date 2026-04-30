"""Tests for ConversationStore — JSON file-based CRUD for conversations."""

from __future__ import annotations

import json
import re
from pathlib import Path
from datetime import datetime, timezone

import pytest

from ikki.tui.conversation_store import (
    Conversation,
    ConversationMeta,
    ConversationStore,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def tmp_store(tmp_path: Path) -> ConversationStore:
    """Create a ConversationStore backed by a temporary directory."""
    return ConversationStore(base_dir=tmp_path / "conversations")


# ---------------------------------------------------------------------------
# Conversation / ConversationMeta dataclasses
# ---------------------------------------------------------------------------


class TestDataclasses:
    """Verify dataclass structure and defaults."""

    def test_conversation_dataclass_fields(self) -> None:
        conv = Conversation(id="c1", name="Test", created_at="2025-01-01T00:00:00+00:00")
        assert conv.id == "c1"
        assert conv.name == "Test"
        assert conv.messages == []

    def test_conversation_with_messages(self) -> None:
        msgs = [{"role": "user", "content": "Hello"}]
        conv = Conversation(
            id="c1", name="Test", created_at="2025-01-01T00:00:00+00:00", messages=msgs
        )
        assert len(conv.messages) == 1
        assert conv.messages[0]["role"] == "user"

    def test_conversation_meta_fields(self) -> None:
        meta = ConversationMeta(
            id="c1", name="Test", created_at="2025-01-01T00:00:00+00:00", message_count=5
        )
        assert meta.id == "c1"
        assert meta.message_count == 5


# ---------------------------------------------------------------------------
# create()
# ---------------------------------------------------------------------------


class TestCreate:
    def test_create_generates_id_and_name(self, tmp_store: ConversationStore) -> None:
        conv = tmp_store.create("What is the meaning of life?")
        # ID format: conv-YYYYMMDD-HHMMSS-XXXX
        assert re.match(r"^conv-\d{8}-\d{6}-[0-9a-f]{4}$", conv.id)
        assert conv.name == "What is the meaning of life?"
        assert conv.messages == []
        # File created on disk
        json_path = tmp_store.get_dir() / f"{conv.id}.json"
        assert json_path.exists()

    def test_create_empty_uses_default_name(self, tmp_store: ConversationStore) -> None:
        conv = tmp_store.create()
        assert conv.name == "New conversation"

    def test_create_whitespace_only_uses_default_name(self, tmp_store: ConversationStore) -> None:
        conv = tmp_store.create("   ")
        assert conv.name == "New conversation"

    def test_create_truncates_long_name(self, tmp_store: ConversationStore) -> None:
        long_msg = "a" * 100
        conv = tmp_store.create(long_msg)
        assert len(conv.name) == 30
        assert conv.name == "a" * 30

    def test_create_special_characters_in_name(self, tmp_store: ConversationStore) -> None:
        conv = tmp_store.create("Hello <world> & 'friends'!")
        assert conv.name == "Hello <world> & 'friends'!"

    def test_create_persists_json(self, tmp_store: ConversationStore) -> None:
        conv = tmp_store.create("Test message")
        json_path = tmp_store.get_dir() / f"{conv.id}.json"
        data = json.loads(json_path.read_text())
        assert data["id"] == conv.id
        assert data["name"] == conv.name
        assert data["messages"] == []
        assert "created_at" in data


# ---------------------------------------------------------------------------
# list()
# ---------------------------------------------------------------------------


class TestList:
    def test_list_empty_dir(self, tmp_store: ConversationStore) -> None:
        assert tmp_store.list() == []

    def test_list_returns_sorted(self, tmp_store: ConversationStore) -> None:
        """Create 3 conversations, verify sorted by created_at desc."""
        # Create first conversation
        conv1 = tmp_store.create("First")
        # Sleep a tiny bit to ensure different timestamps
        import time
        time.sleep(0.05)
        conv2 = tmp_store.create("Second")
        time.sleep(0.05)
        conv3 = tmp_store.create("Third")

        result = tmp_store.list()
        assert len(result) == 3
        # Newest first
        assert result[0].id == conv3.id
        assert result[1].id == conv2.id
        assert result[2].id == conv1.id

    def test_list_skips_invalid_json(self, tmp_store: ConversationStore) -> None:
        """Invalid JSON files in the directory are skipped."""
        # Create a valid conversation
        tmp_store.create("Valid")
        # Write an invalid JSON file
        bad_file = tmp_store.get_dir() / "bad-file.json"
        bad_file.write_text("{not valid json")

        result = tmp_store.list()
        assert len(result) == 1
        assert "Valid" in result[0].name

    def test_list_skips_non_conversation_json(self, tmp_store: ConversationStore) -> None:
        """JSON files without an 'id' field are skipped."""
        other_file = tmp_store.get_dir() / "something-else.json"
        other_file.write_text(json.dumps({"foo": "bar"}))

        result = tmp_store.list()
        assert len(result) == 0

    def test_list_returns_meta_with_message_count(self, tmp_store: ConversationStore) -> None:
        conv = tmp_store.create("Test")
        # Manually add messages to the file
        json_path = tmp_store.get_dir() / f"{conv.id}.json"
        data = json.loads(json_path.read_text())
        data["messages"] = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there"},
        ]
        json_path.write_text(json.dumps(data, indent=2))

        result = tmp_store.list()
        assert len(result) == 1
        assert result[0].message_count == 2


# ---------------------------------------------------------------------------
# load()
# ---------------------------------------------------------------------------


class TestLoad:
    def test_load_round_trip(self, tmp_store: ConversationStore) -> None:
        conv = tmp_store.create("Round trip test")
        loaded = tmp_store.load(conv.id)
        assert loaded is not None
        assert loaded.id == conv.id
        assert loaded.name == conv.name
        assert loaded.created_at == conv.created_at
        assert loaded.messages == []

    def test_load_missing_returns_none(self, tmp_store: ConversationStore) -> None:
        result = tmp_store.load("non-existent-id")
        assert result is None

    def test_load_invalid_json_returns_none(self, tmp_store: ConversationStore) -> None:
        bad_file = tmp_store.get_dir() / "bad-conv.json"
        bad_file.write_text("{invalid json")
        result = tmp_store.load("bad-conv")
        assert result is None

    def test_load_returns_conversation_with_messages(self, tmp_store: ConversationStore) -> None:
        conv = tmp_store.create("Test")
        msgs = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
        ]
        tmp_store.save(conv.id, msgs)
        loaded = tmp_store.load(conv.id)
        assert loaded is not None
        assert loaded.messages == msgs


# ---------------------------------------------------------------------------
# save()
# ---------------------------------------------------------------------------


class TestSave:
    def test_save_updates_messages(self, tmp_store: ConversationStore) -> None:
        conv = tmp_store.create("Test")
        msgs = [{"role": "user", "content": "Hello"}]
        tmp_store.save(conv.id, msgs)

        loaded = tmp_store.load(conv.id)
        assert loaded is not None
        assert loaded.messages == msgs

    def test_save_derives_name(self, tmp_store: ConversationStore) -> None:
        conv = tmp_store.create("")  # Name is "New conversation"
        msgs = [{"role": "user", "content": "How do I cook pasta?"}]
        tmp_store.save(conv.id, msgs)

        loaded = tmp_store.load(conv.id)
        assert loaded is not None
        assert loaded.name == "How do I cook pasta?"

    def test_save_derives_name_from_first_user_message(self, tmp_store: ConversationStore) -> None:
        conv = tmp_store.create("")  # Name is "New conversation"
        msgs = [
            {"role": "user", "content": "Recipe for cookies?"},
            {"role": "assistant", "content": "Here you go..."},
            {"role": "user", "content": "Second message"},
        ]
        tmp_store.save(conv.id, msgs)

        loaded = tmp_store.load(conv.id)
        assert loaded is not None
        # Name derived from FIRST user message, not second
        assert loaded.name == "Recipe for cookies?"

    def test_save_does_not_override_existing_name(self, tmp_store: ConversationStore) -> None:
        conv = tmp_store.create("Existing Name")
        msgs = [{"role": "user", "content": "Different message"}]
        tmp_store.save(conv.id, msgs)

        loaded = tmp_store.load(conv.id)
        assert loaded is not None
        assert loaded.name == "Existing Name"

    def test_save_overwrites_existing(self, tmp_store: ConversationStore) -> None:
        conv = tmp_store.create("Test")
        tmp_store.save(conv.id, [{"role": "user", "content": "First save"}])
        tmp_store.save(conv.id, [{"role": "user", "content": "Second save"}])

        loaded = tmp_store.load(conv.id)
        assert loaded is not None
        assert len(loaded.messages) == 1
        assert loaded.messages[0]["content"] == "Second save"

    def test_save_creates_if_missing(self, tmp_store: ConversationStore) -> None:
        """Save to a non-existent conversation creates it."""
        tmp_store.save("new-conv-123", [{"role": "user", "content": "Hello"}])
        loaded = tmp_store.load("new-conv-123")
        assert loaded is not None
        assert loaded.id == "new-conv-123"
        assert len(loaded.messages) == 1

    def test_save_derives_name_truncates_to_30(self, tmp_store: ConversationStore) -> None:
        conv = tmp_store.create("")
        long_msg = [{"role": "user", "content": "x" * 100}]
        tmp_store.save(conv.id, long_msg)

        loaded = tmp_store.load(conv.id)
        assert loaded is not None
        assert len(loaded.name) == 30


# ---------------------------------------------------------------------------
# delete()
# ---------------------------------------------------------------------------


class TestDelete:
    def test_delete_removes_file(self, tmp_store: ConversationStore) -> None:
        conv = tmp_store.create("To delete")
        json_path = tmp_store.get_dir() / f"{conv.id}.json"
        assert json_path.exists()

        tmp_store.delete(conv.id)
        assert not json_path.exists()

    def test_delete_removes_from_list(self, tmp_store: ConversationStore) -> None:
        conv = tmp_store.create("To delete")
        assert len(tmp_store.list()) == 1

        tmp_store.delete(conv.id)
        assert len(tmp_store.list()) == 0

    def test_delete_nonexistent_is_noop(self, tmp_store: ConversationStore) -> None:
        """Deleting a non-existent conversation doesn't raise."""
        tmp_store.delete("does-not-exist")  # Should not raise


# ---------------------------------------------------------------------------
# get_dir()
# ---------------------------------------------------------------------------


class TestGetDir:
    def test_get_dir_returns_path(self, tmp_store: ConversationStore) -> None:
        d = tmp_store.get_dir()
        assert isinstance(d, Path)
        assert d.exists()
        assert d.is_dir()

    def test_get_dir_matches_base_dir(self, tmp_path: Path) -> None:
        custom = tmp_path / "custom" / "convs"
        store = ConversationStore(base_dir=custom)
        assert store.get_dir() == custom
        assert custom.exists()


# ---------------------------------------------------------------------------
# Directory auto-creation
# ---------------------------------------------------------------------------


class TestAutoCreate:
    def test_init_creates_directory(self, tmp_path: Path) -> None:
        deep_dir = tmp_path / "a" / "b" / "c" / "conversations"
        assert not deep_dir.exists()

        store = ConversationStore(base_dir=deep_dir)
        assert deep_dir.exists()
        assert deep_dir.is_dir()
