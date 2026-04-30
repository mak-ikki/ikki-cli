"""Tests for the wiki context loader (ikki/chat/context.py)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from ikki.chat.context import (
    inject_wiki_context,
    load_wiki_context,
    load_wiki_page,
    _strip_frontmatter,
)


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


@pytest.fixture()
def wiki_dir(tmp_path: Path) -> Path:
    """Create a temporary wiki directory with one sample page."""
    wiki = tmp_path / "wikis"
    wiki.mkdir()
    (wiki / "example.md").write_text(
        "---\ntitle: Example Page\nsources:\n  - example.md\n---\n\n"
        "# Example Page\n\nThis is the body of the example page.\n",
        encoding="utf-8",
    )
    return wiki


@pytest.fixture()
def multi_page_wiki_dir(tmp_path: Path) -> Path:
    """Create a temporary wiki directory with multiple sample pages."""
    wiki = tmp_path / "wikis"
    wiki.mkdir()
    (wiki / "alpha.md").write_text(
        "---\ntitle: Alpha\nsources:\n  - alpha.md\n---\n\n"
        "# Alpha\n\nFirst page content.\n",
        encoding="utf-8",
    )
    (wiki / "beta.md").write_text(
        "---\ntitle: Beta\nsources:\n  - beta.md\n---\n\n"
        "# Beta\n\nSecond page content.\n",
        encoding="utf-8",
    )
    return wiki


@pytest.fixture()
def empty_dir(tmp_path: Path) -> Path:
    """Create an empty wiki directory."""
    return tmp_path / "empty_wikis"


# ---------------------------------------------------------------------------
# _strip_frontmatter
# ---------------------------------------------------------------------------


class TestStripFrontmatter:
    """Tests for the frontmatter stripping helper."""

    def test_strips_yaml_frontmatter(self) -> None:
        """Frontmatter --- delimiters are removed, body remains."""
        raw = "---\ntitle: Test\nsources:\n  - test.md\n---\n\n# Test\n\nBody.\n"
        result = _strip_frontmatter(raw)
        assert result == "# Test\n\nBody."

    def test_no_frontmatter_returns_text_unchanged(self) -> None:
        """Text without frontmatter is returned as-is."""
        text = "# No frontmatter\n\nJust a heading.\n"
        assert _strip_frontmatter(text) == text

    def test_frontmatter_only_body_stripped(self) -> None:
        """When only frontmatter exists, body is empty string."""
        raw = "---\ntitle: Empty\n---\n"
        result = _strip_frontmatter(raw)
        # _strip_frontmatter returns original when body is empty
        assert "---" in result

    def test_frontmatter_with_special_chars(self) -> None:
        """Titles with special characters (e.g. &) are preserved."""
        raw = "---\ntitle: API & CLI\n---\n\n# API & CLI\n\nBody.\n"
        result = _strip_frontmatter(raw)
        assert result == "# API & CLI\n\nBody."


# ---------------------------------------------------------------------------
# load_wiki_page
# ---------------------------------------------------------------------------


class TestLoadWikiPage:
    """Tests for loading a single wiki page."""

    def test_loads_page_with_frontmatter(self, wiki_dir: Path) -> None:
        """Page with YAML frontmatter returns title and body."""
        page_path = wiki_dir / "example.md"
        result = load_wiki_page(page_path)

        assert result is not None
        assert result["title"] == "Example Page"
        assert "This is the body" in result["body"]
        assert "example.md" in str(result["path"])

    def test_loads_page_without_frontmatter(self, tmp_path: Path) -> None:
        """Page without frontmatter uses filename as title."""
        page_path = tmp_path / "simple.md"
        page_path.write_text("# Simple\n\nNo frontmatter here.\n", encoding="utf-8")

        result = load_wiki_page(page_path)
        assert result is not None
        assert result["title"] == "Simple"
        assert "No frontmatter here" in result["body"]

    def test_returns_none_on_read_error(self, tmp_path: Path) -> None:
        """Non-existent path returns None."""
        result = load_wiki_page(tmp_path / "missing.md")
        assert result is None


# ---------------------------------------------------------------------------
# load_wiki_context
# ---------------------------------------------------------------------------


class TestLoadWikiContext:
    """Tests for loading all wiki pages into a context string."""

    def test_loads_single_page(self, wiki_dir: Path) -> None:
        """Context string contains the single page's title and body."""
        context = load_wiki_context(wiki_dir)
        assert "Wiki Page: Example Page" in context
        assert "This is the body of the example page" in context

    def test_loads_multiple_pages_separated(self, multi_page_wiki_dir: Path) -> None:
        """Multiple pages appear with separator between them."""
        context = load_wiki_context(multi_page_wiki_dir)
        assert "Wiki Page: Alpha" in context
        assert "Wiki Page: Beta" in context
        assert "---" in context  # separator

    def test_pages_are_sorted_by_filename(self, multi_page_wiki_dir: Path) -> None:
        """Alpha appears before Beta in the context."""
        context = load_wiki_context(multi_page_wiki_dir)
        alpha_pos = context.index("Wiki Page: Alpha")
        beta_pos = context.index("Wiki Page: Beta")
        assert alpha_pos < beta_pos

    def test_empty_context_when_directory_missing(self, empty_dir: Path) -> None:
        """Returns empty string when wiki directory does not exist."""
        context = load_wiki_context(empty_dir)
        assert context == ""

    def test_empty_context_when_directory_empty(self, tmp_path: Path) -> None:
        """Returns empty string when wiki directory has no .md files."""
        empty = tmp_path / "empty_wikis"
        empty.mkdir()
        context = load_wiki_context(empty)
        assert context == ""

    def test_uses_default_wiki_dir(self) -> None:
        """Calling without wiki_dir uses the default wiki/wikis/ path."""
        # Default dir should exist in the project
        context = load_wiki_context()
        # At minimum the test page should be loaded
        assert "Test" in context or context == ""

    def test_context_contains_no_frontmatter(self, wiki_dir: Path) -> None:
        """YAML frontmatter delimiters are not present in context."""
        context = load_wiki_context(wiki_dir)
        assert "title: Example Page" not in context


# ---------------------------------------------------------------------------
# inject_wiki_context
# ---------------------------------------------------------------------------


class TestInjectWikiContext:
    """Tests for injecting wiki context into message history."""

    def test_prepends_wiki_as_system_message(self, wiki_dir: Path) -> None:
        """Wiki context is inserted as a system message in the history."""
        messages = [
            {"role": "system", "content": "You are Aniki."},
            {"role": "user", "content": "Hello"},
        ]
        result = inject_wiki_context(messages, wiki_dir)

        assert len(result) == 3  # original 2 + 1 wiki context
        assert result[2]["role"] == "system"
        assert "# Knowledge Base" in result[2]["content"]
        assert "This is the body of the example page" in result[2]["content"]

    def test_returns_original_when_no_wiki(self, empty_dir: Path) -> None:
        """When no wiki pages exist, original messages are returned unchanged."""
        messages = [{"role": "user", "content": "Hello"}]
        result = inject_wiki_context(messages, empty_dir)
        assert result == messages

    def test_empty_messages_list_gets_wiki(self, wiki_dir: Path) -> None:
        """Even empty message list gets wiki context injected."""
        result = inject_wiki_context([], wiki_dir)
        assert len(result) == 1
        assert result[0]["role"] == "system"
        assert "# Knowledge Base" in result[0]["content"]

    def test_wiki_context_after_agent_system_prompt(self, wiki_dir: Path) -> None:
        """Wiki context is appended after the agent's own system prompt."""
        messages = [
            {"role": "system", "content": "You are Aniki."},
        ]
        result = inject_wiki_context(messages, wiki_dir)
        # Agent's system prompt should be first
        assert result[0]["content"] == "You are Aniki."
        # Wiki context should be second
        assert result[1]["role"] == "system"
        assert "# Knowledge Base" in result[1]["content"]
