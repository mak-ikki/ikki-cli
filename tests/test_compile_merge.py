"""Tests for ikki.wiki.compile merge mode — LLM merge decisions and parsing."""

from __future__ import annotations

from pathlib import Path

import pytest

from ikki.wiki.compile import (
    MERGE_SYSTEM_PROMPT,
    MergeDecision,
    _build_merge_user_prompt,
    _load_existing_pages,
    _parse_llm_response,
    _parse_merge_response,
)
from ikki.wiki.scanner import SourceEntry


def _make_entry(filename: str, content: str) -> SourceEntry:
    return SourceEntry(path=Path(filename), content=content, filename=filename)


# ── MergeDecision ─────────────────────────────────────────────────────


class TestMergeDecision:
    def test_valid_decisions(self):
        assert MergeDecision.CREATE == "create"
        assert MergeDecision.UPDATE == "update"
        assert MergeDecision.MERGE == "merge"
        assert MergeDecision.SKIP == "skip"
        assert MergeDecision.VALID == {"create", "update", "merge", "skip"}


# ── _load_existing_pages ─────────────────────────────────────────────


class TestLoadExistingPages:
    def test_nonexistent_dir(self, tmp_path):
        pages = _load_existing_pages(tmp_path / "nope")
        assert pages == []

    def test_empty_wiki(self, tmp_path):
        wiki_dir = tmp_path / "wiki" / "wikis"
        wiki_dir.mkdir(parents=True)
        pages = _load_existing_pages(tmp_path / "wiki")
        assert pages == []

    def test_loads_pages(self, tmp_path):
        wiki_dir = tmp_path / "wiki" / "wikis"
        wiki_dir.mkdir(parents=True)
        (wiki_dir / "intro.md").write_text(
            "---\ntitle: Introduction\nsources:\n  - readme.md\n---\n\n# Introduction\n\nWelcome."
        )
        (wiki_dir / "api.md").write_text(
            "---\ntitle: API Guide\nsources:\n  - api-docs.md\n---\n\n# API Guide\n\nEndpoints."
        )
        pages = _load_existing_pages(tmp_path / "wiki")
        assert len(pages) == 2
        # Sorted by filename: api.md before intro.md
        assert pages[0]["title"] == "API Guide"
        assert "api-docs.md" in pages[0]["sources"]
        assert pages[1]["title"] == "Introduction"
        assert "readme.md" in pages[1]["sources"]

    def test_skips_pages_without_frontmatter(self, tmp_path):
        wiki_dir = tmp_path / "wiki" / "wikis"
        wiki_dir.mkdir(parents=True)
        (wiki_dir / "good.md").write_text(
            "---\ntitle: Good Page\n---\n\n# Good Page\n\nContent."
        )
        (wiki_dir / "bad.md").write_text("No frontmatter here.")
        pages = _load_existing_pages(tmp_path / "wiki")
        assert len(pages) == 1
        assert pages[0]["title"] == "Good Page"

    def test_sources_empty_when_not_in_frontmatter(self, tmp_path):
        wiki_dir = tmp_path / "wiki" / "wikis"
        wiki_dir.mkdir(parents=True)
        (wiki_dir / "page.md").write_text(
            "---\ntitle: No Sources\n---\n\n# No Sources\n\nContent."
        )
        pages = _load_existing_pages(tmp_path / "wiki")
        assert pages[0]["sources"] == ""


# ── _build_merge_user_prompt ─────────────────────────────────────────


class TestBuildMergeUserPrompt:
    def test_includes_existing_pages(self):
        sources = [_make_entry("new.md", "new content")]
        existing = [{"title": "Existing Page", "sources": "old.md", "filename": "existing.md"}]
        prompt = _build_merge_user_prompt(sources, existing)
        assert "## Existing Wiki Pages" in prompt
        assert "Existing Page" in prompt
        assert "existing.md" in prompt

    def test_includes_sources(self):
        sources = [_make_entry("new.md", "new content here")]
        prompt = _build_merge_user_prompt(sources, [])
        assert "new.md" in prompt
        assert "new content here" in prompt

    def test_no_existing_pages_message(self):
        sources = [_make_entry("a.md", "content")]
        prompt = _build_merge_user_prompt(sources, [])
        assert "No existing wiki pages" in prompt

    def test_multiple_sources(self):
        sources = [
            _make_entry("a.md", "content a"),
            _make_entry("b.md", "content b"),
        ]
        prompt = _build_merge_user_prompt(sources, [])
        assert "SOURCE 1: a.md" in prompt
        assert "SOURCE 2: b.md" in prompt
        assert "content a" in prompt
        assert "content b" in prompt


# ── _parse_merge_response ─────────────────────────────────────────────


def _build_page(title: str, decision: str, body: str, sources: str = "") -> str:
    """Helper to build a page with frontmatter."""
    return f"---\ntitle: {title}\ndecision: {decision}\n---\n\n#{title}\n\n{body}"


class TestParseMergeResponse:
    def test_parse_create_decision(self):
        response = _build_page("New Feature", "create", "New feature content.")
        result = _parse_merge_response(response)
        assert "new-feature" in result
        assert result["new-feature"][0] == "create"

    def test_parse_update_decision(self):
        response = _build_page("Existing Page", "update", "Updated content.")
        result = _parse_merge_response(response)
        assert "existing-page" in result
        assert result["existing-page"][0] == "update"

    def test_parse_merge_decision(self):
        response = _build_page("Related Page", "merge", "Merged content.")
        result = _parse_merge_response(response)
        assert "related-page" in result
        assert result["related-page"][0] == "merge"

    def test_default_to_create_when_no_decision(self):
        response = "---\ntitle: No Decision\n---\n\n# No Decision\n\nContent."
        result = _parse_merge_response(response)
        assert "no-decision" in result
        assert result["no-decision"][0] == "create"

    def test_invalid_decision_defaults_to_create(self):
        response = "---\ntitle: Bad\ndecision: destroy\n---\n\n# Bad\n\nContent."
        result = _parse_merge_response(response)
        assert "bad" in result
        assert result["bad"][0] == "create"

    def test_empty_response(self):
        result = _parse_merge_response("")
        assert result == {}

    def test_multiple_pages(self):
        response = (
            _build_page("Page One", "create", "Content one.")
            + "\n\n"
            + _build_page("Page Two", "update", "Content two.")
        )
        result = _parse_merge_response(response)
        assert "page-one" in result
        assert "page-two" in result
        assert result["page-one"][0] == "create"
        assert result["page-two"][0] == "update"

    def test_duplicate_titles_deduplicated(self):
        """Duplicate titles get numbered suffixes."""
        response = _build_page("Duplicate", "create", "First.") + "\n\n" + _build_page("Duplicate", "update", "Second.")
        result = _parse_merge_response(response)
        assert "duplicate" in result
        assert "duplicate-1" in result

    def test_content_includes_frontmatter(self):
        response = _build_page("Test", "create", "Body text.")
        result = _parse_merge_response(response)
        content = result["test"][1]
        assert content.startswith("---")
        assert "title: Test" in content
        assert "Body text." in content


# ── _parse_llm_response (standard mode still works) ──────────────────


class TestParseLlmResponseStandard:
    def test_standard_parsing(self):
        response = (
            "---\ntitle: Test Page\nsources:\n  - test.md\n---\n\n# Test Page\n\nBody."
        )
        result = _parse_llm_response(response)
        assert "test-page" in result

    def test_no_decision_field_in_standard(self):
        """Standard parser doesn't extract decisions, just content."""
        response = (
            "---\ntitle: Page\ndecision: create\nsources:\n  - x.md\n---\n\n# Page\n\nBody."
        )
        result = _parse_llm_response(response)
        assert "page" in result
        # decision field is preserved in frontmatter content
        assert "decision" in result["page"]


# ── MERGE_SYSTEM_PROMPT content ──────────────────────────────────────


class TestMergeSystemPrompt:
    def test_mentions_create(self):
        assert "create" in MERGE_SYSTEM_PROMPT

    def test_mentions_update(self):
        assert "update" in MERGE_SYSTEM_PROMPT

    def test_mentions_merge(self):
        assert "merge" in MERGE_SYSTEM_PROMPT

    def test_instructs_decision_field(self):
        assert "decision:" in MERGE_SYSTEM_PROMPT

    def test_instructs_same_title_for_update(self):
        assert "SAME title" in MERGE_SYSTEM_PROMPT
