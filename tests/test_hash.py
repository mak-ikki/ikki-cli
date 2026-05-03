"""Tests for ikki.wiki.hash — hash-based change detection."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from ikki.wiki.hash import (
    SourceDiff,
    compute_diff,
    content_hash,
    diff_sources,
    hash_existing_wiki,
    hash_sources,
    load_hash_store,
    save_hash_store,
    update_hash_store,
)
from ikki.wiki.scanner import SourceEntry


def _make_entry(filename: str, content: str, path: str | None = None) -> SourceEntry:
    """Create a SourceEntry for testing."""
    if path is None:
        path = filename
    return SourceEntry(path=Path(path), content=content, filename=filename)


# ── content_hash ──────────────────────────────────────────────────────


class TestContentHash:
    def test_stability(self):
        """Same content → same hash."""
        h1 = content_hash("hello world")
        h2 = content_hash("hello world")
        assert h1 == h2

    def test_sensitivity(self):
        """Different content → different hash."""
        h1 = content_hash("hello world")
        h2 = content_hash("hello worlD")  # capital D
        assert h1 != h2

    def test_format(self):
        """SHA-256 produces 64-char hex string."""
        h = content_hash("test")
        assert len(h) == 64
        assert all(c in "0123456789abcdef" for c in h)

    def test_unicode(self):
        """Unicode content hashes without error."""
        h = content_hash("bonjour le monde 🌍")
        assert len(h) == 64

    def test_empty(self):
        """Empty string produces valid hash."""
        h = content_hash("")
        assert len(h) == 64


# ── hash_sources ──────────────────────────────────────────────────────


class TestHashSources:
    def test_single_source(self):
        entries = [_make_entry("a.md", "content a")]
        result = hash_sources(entries)
        assert len(result) == 1
        assert "a.md" in result
        assert result["a.md"] == content_hash("content a")

    def test_multiple_sources(self):
        entries = [
            _make_entry("a.md", "content a"),
            _make_entry("b.md", "content b"),
        ]
        result = hash_sources(entries)
        assert len(result) == 2
        assert result["a.md"] == content_hash("content a")
        assert result["b.md"] == content_hash("content b")

    def test_empty(self):
        result = hash_sources([])
        assert result == {}

    def test_same_content_different_files(self):
        entries = [
            _make_entry("a.md", "same"),
            _make_entry("b.md", "same"),
        ]
        result = hash_sources(entries)
        assert result["a.md"] == result["b.md"]  # same content → same hash


# ── hash_existing_wiki ───────────────────────────────────────────────


class TestHashExistingWiki:
    def test_nonexistent_dir(self, tmp_path):
        result = hash_existing_wiki(tmp_path / "nope")
        assert result == {}

    def test_empty_wiki(self, tmp_path):
        wiki_dir = tmp_path / "wiki" / "wikis"
        wiki_dir.mkdir(parents=True)
        result = hash_existing_wiki(tmp_path / "wiki")
        assert result == {}

    def test_with_pages(self, tmp_path):
        wiki_dir = tmp_path / "wiki" / "wikis"
        wiki_dir.mkdir(parents=True)
        (wiki_dir / "page-a.md").write_text("page a content")
        (wiki_dir / "page-b.md").write_text("page b content")
        result = hash_existing_wiki(tmp_path / "wiki")
        assert len(result) == 2
        assert "page-a.md" in result
        assert result["page-a.md"] == content_hash("page a content")

    def test_ignores_non_md(self, tmp_path):
        wiki_dir = tmp_path / "wiki" / "wikis"
        wiki_dir.mkdir(parents=True)
        (wiki_dir / "page.md").write_text("md content")
        (wiki_dir / "page.txt").write_text("txt content")
        result = hash_existing_wiki(tmp_path / "wiki")
        assert len(result) == 1
        assert "page.md" in result


# ── load_hash_store / save_hash_store ────────────────────────────────


class TestHashStore:
    def test_load_nonexistent(self, tmp_path):
        result = load_hash_store(tmp_path / "nope.json")
        assert result == {"sources": {}, "pages": {}}

    def test_save_and_load_roundtrip(self, tmp_path):
        path = tmp_path / "hashes.json"
        store = {
            "sources": {"a.md": "abc123", "b.md": "def456"},
            "pages": {"page-a.md": "789xyz"},
        }
        save_hash_store(path, store)
        loaded = load_hash_store(path)
        assert loaded == store

    def test_load_corrupt_json(self, tmp_path):
        path = tmp_path / "hashes.json"
        path.write_text("not json at all{{{")
        result = load_hash_store(path)
        assert result == {"sources": {}, "pages": {}}

    def test_load_missing_keys(self, tmp_path):
        path = tmp_path / "hashes.json"
        path.write_text("{}")
        result = load_hash_store(path)
        assert result == {"sources": {}, "pages": {}}

    def test_save_creates_parent_dirs(self, tmp_path):
        path = tmp_path / "deep" / "nested" / "hashes.json"
        store = {"sources": {}, "pages": {}}
        save_hash_store(path, store)
        assert path.is_file()

    def test_save_format_is_json(self, tmp_path):
        path = tmp_path / "hashes.json"
        save_hash_store(path, {"sources": {"a.md": "h1"}, "pages": {}})
        data = json.loads(path.read_text())
        assert data == {"sources": {"a.md": "h1"}, "pages": {}}


# ── diff_sources ──────────────────────────────────────────────────────


class TestDiffSources:
    def test_all_added(self):
        current = {"a.md": "h1", "b.md": "h2"}
        stored = {}
        diff = diff_sources(current, stored)
        assert diff.added == ["a.md", "b.md"]
        assert diff.modified == []
        assert diff.removed == []
        assert diff.unchanged == []
        assert diff.has_changes

    def test_all_removed(self):
        current = {}
        stored = {"a.md": "h1", "b.md": "h2"}
        diff = diff_sources(current, stored)
        assert diff.added == []
        assert diff.modified == []
        assert diff.removed == ["a.md", "b.md"]
        assert diff.unchanged == []
        assert diff.has_changes

    def test_all_modified(self):
        current = {"a.md": "new1", "b.md": "new2"}
        stored = {"a.md": "old1", "b.md": "old2"}
        diff = diff_sources(current, stored)
        assert diff.added == []
        assert diff.modified == ["a.md", "b.md"]
        assert diff.removed == []
        assert diff.unchanged == []
        assert diff.has_changes

    def test_all_unchanged(self):
        current = {"a.md": "h1", "b.md": "h2"}
        stored = {"a.md": "h1", "b.md": "h2"}
        diff = diff_sources(current, stored)
        assert diff.added == []
        assert diff.modified == []
        assert diff.removed == []
        assert diff.unchanged == ["a.md", "b.md"]
        assert not diff.has_changes

    def test_mixed(self):
        current = {"a.md": "h1", "b.md": "new2", "c.md": "h3"}
        stored = {"a.md": "h1", "b.md": "old2", "d.md": "h4"}
        diff = diff_sources(current, stored)
        assert diff.added == ["c.md"]
        assert diff.modified == ["b.md"]
        assert diff.removed == ["d.md"]
        assert diff.unchanged == ["a.md"]
        assert diff.has_changes

    def test_empty_both(self):
        diff = diff_sources({}, {})
        assert not diff.has_changes
        assert diff.added == []
        assert diff.modified == []
        assert diff.removed == []

    def test_changed_property(self):
        current = {"a.md": "h1", "b.md": "new2", "c.md": "h3"}
        stored = {"a.md": "h1", "b.md": "old2", "d.md": "h4"}
        diff = diff_sources(current, stored)
        assert diff.changed == ["c.md", "b.md"]


# ── SourceDiff ────────────────────────────────────────────────────────


class TestSourceDiff:
    def test_has_changes_false_when_empty(self):
        diff = SourceDiff()
        assert not diff.has_changes

    def test_has_changes_true_for_added(self):
        diff = SourceDiff(added=["a.md"])
        assert diff.has_changes

    def test_has_changes_true_for_modified(self):
        diff = SourceDiff(modified=["a.md"])
        assert diff.has_changes

    def test_has_changes_true_for_removed(self):
        diff = SourceDiff(removed=["a.md"])
        assert diff.has_changes

    def test_unchanged_does_not_trigger_has_changes(self):
        diff = SourceDiff(unchanged=["a.md"])
        assert not diff.has_changes


# ── compute_diff ──────────────────────────────────────────────────────


class TestComputeDiff:
    def test_first_run_all_added(self, tmp_path):
        path = tmp_path / "hashes.json"
        sources = [_make_entry("a.md", "content a"), _make_entry("b.md", "content b")]
        diff = compute_diff(sources, path)
        assert set(diff.added) == {"a.md", "b.md"}
        assert not diff.modified
        assert not diff.removed

    def test_second_run_unchanged(self, tmp_path):
        path = tmp_path / "hashes.json"
        sources = [_make_entry("a.md", "content a"), _make_entry("b.md", "content b")]
        # Simulate first run
        save_hash_store(path, {"sources": hash_sources(sources), "pages": {}})
        # Second run with same content
        diff = compute_diff(sources, path)
        assert not diff.has_changes
        assert set(diff.unchanged) == {"a.md", "b.md"}

    def test_detects_modification(self, tmp_path):
        path = tmp_path / "hashes.json"
        old_sources = [_make_entry("a.md", "old content")]
        save_hash_store(path, {"sources": hash_sources(old_sources), "pages": {}})
        # Now modify
        new_sources = [_make_entry("a.md", "new content")]
        diff = compute_diff(new_sources, path)
        assert diff.modified == ["a.md"]
        assert not diff.added

    def test_detects_removal(self, tmp_path):
        path = tmp_path / "hashes.json"
        old_sources = [_make_entry("a.md", "content"), _make_entry("b.md", "content")]
        save_hash_store(path, {"sources": hash_sources(old_sources), "pages": {}})
        # Remove b.md
        new_sources = [_make_entry("a.md", "content")]
        diff = compute_diff(new_sources, path)
        assert diff.removed == ["b.md"]


# ── update_hash_store ────────────────────────────────────────────────


class TestUpdateHashStore:
    def test_updates_after_ingest(self, tmp_path):
        hash_path = tmp_path / "hashes.json"
        wiki_dir = tmp_path / "wiki"
        wiki_wikis = wiki_dir / "wikis"
        wiki_wikis.mkdir(parents=True)

        sources = [_make_entry("a.md", "content a"), _make_entry("b.md", "content b")]
        (wiki_wikis / "page-a.md").write_text("# Page A")
        (wiki_wikis / "page-b.md").write_text("# Page B")

        update_hash_store(hash_path, sources, wiki_dir)

        store = load_hash_store(hash_path)
        assert len(store["sources"]) == 2
        assert len(store["pages"]) == 2
        assert "a.md" in store["sources"]
        assert "page-a.md" in store["pages"]
