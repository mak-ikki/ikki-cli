"""Tests for ikki.chat.retrieval — contextual wiki page retrieval."""

from __future__ import annotations

from pathlib import Path

import pytest

from ikki.chat.retrieval import (
    _score_page,
    _tokenize,
    find_relevant_pages,
    format_retrieval_context,
)


# ── _tokenize ─────────────────────────────────────────────────────────


class TestTokenize:
    def test_basic(self):
        tokens = _tokenize("Hello world")
        assert tokens == ["hello", "world"]

    def test_filters_stop_words(self):
        tokens = _tokenize("the quick brown fox")
        assert "the" not in tokens
        assert "quick" in tokens
        assert "brown" in tokens
        assert "fox" in tokens

    def test_lowercase(self):
        tokens = _tokenize("Hello WORLD Test")
        assert tokens == ["hello", "world", "test"]

    def test_single_chars_filtered(self):
        tokens = _tokenize("a b c test word")
        assert "a" not in tokens
        assert "b" not in tokens
        assert "c" not in tokens
        assert "test" in tokens

    def test_numbers(self):
        tokens = _tokenize("version 2.0 release 3")
        assert "version" in tokens
        assert "release" in tokens

    def test_empty(self):
        assert _tokenize("") == []

    def test_only_stop_words(self):
        tokens = _tokenize("the a an is are was")
        assert tokens == []


# ── _score_page ───────────────────────────────────────────────────────


class TestScorePage:
    def test_title_match_higher_score(self):
        title = "Python Testing"
        body = "Some content about other things"
        tokens = _tokenize("python testing")
        title_score = _score_page(title, body, tokens)
        assert title_score >= 20  # 10 per title token

    def test_body_match_lower_score(self):
        title = "Unrelated"
        body = "Python testing is important"
        tokens = _tokenize("python testing")
        score = _score_page(title, body, tokens)
        assert 0 < score < 20  # body only

    def test_no_match_zero(self):
        score = _score_page("Python", "Hello world", _tokenize("database"))
        assert score == 0

    def test_title_beats_body(self):
        tokens = _tokenize("testing")
        title_score = _score_page("Testing Guide", "some content", tokens)
        body_score = _score_page("Other", "testing testing testing testing testing testing", tokens)
        assert title_score > body_score

    def test_body_count_capped(self):
        """Body token count is capped at 5."""
        tokens = _tokenize("testing")
        body = "testing " * 20
        score = _score_page("Other", body, tokens)
        assert score <= 5  # capped at 5 for body


# ── find_relevant_pages ──────────────────────────────────────────────


class TestFindRelevantPages:
    def _setup_wiki(self, tmp_path, pages: dict[str, str]) -> Path:
        wiki_dir = tmp_path / "wiki" / "wikis"
        wiki_dir.mkdir(parents=True)
        for name, content in pages.items():
            (wiki_dir / f"{name}.md").write_text(content)
        return tmp_path / "wiki"

    def test_returns_results(self, tmp_path):
        wiki = self._setup_wiki(tmp_path, {
            "testing": "---\ntitle: Testing Guide\n---\n\n# Testing Guide\n\nHow to test Python code.",
        })
        results = find_relevant_pages(
            "how to test",
            wiki_dir=wiki / "wikis",
            top_k=3,
        )
        assert len(results) == 1
        assert results[0]["title"] == "Testing Guide"

    def test_ranking_by_relevance(self, tmp_path):
        wiki = self._setup_wiki(tmp_path, {
            "testing": "---\ntitle: Testing Guide\n---\n\n# Testing Guide\n\nAbout testing.",
            "setup": "---\ntitle: Project Setup\n---\n\n# Setup\n\nTesting is mentioned here.",
        })
        results = find_relevant_pages(
            "testing",
            wiki_dir=wiki / "wikis",
            top_k=5,
        )
        assert len(results) == 2
        assert results[0]["title"] == "Testing Guide"  # higher score

    def test_respects_top_k(self, tmp_path):
        wiki = self._setup_wiki(tmp_path, {
            "a": "---\ntitle: Page A\n---\n\n# A\n\nPython content here.",
            "b": "---\ntitle: Page B\n---\n\n# B\n\nPython stuff here.",
            "c": "---\ntitle: Page C\n---\n\n# C\n\nPython things here.",
        })
        results = find_relevant_pages(
            "python",
            wiki_dir=wiki / "wikis",
            top_k=2,
        )
        assert len(results) <= 2

    def test_empty_wiki(self, tmp_path):
        wiki_dir = tmp_path / "wiki" / "wikis"
        wiki_dir.mkdir(parents=True)
        results = find_relevant_pages("test", wiki_dir=wiki_dir)
        assert results == []

    def test_nonexistent_wiki(self, tmp_path):
        results = find_relevant_pages(
            "test",
            wiki_dir=tmp_path / "nope",
        )
        assert results == []

    def test_no_results_for_unrelated_query(self, tmp_path):
        wiki = self._setup_wiki(tmp_path, {
            "testing": "---\ntitle: Testing\n---\n\n# Testing\n\nAbout testing.",
        })
        results = find_relevant_pages(
            "quantum physics",
            wiki_dir=wiki / "wikis",
        )
        assert results == []

    def test_result_has_required_fields(self, tmp_path):
        wiki = self._setup_wiki(tmp_path, {
            "page": "---\ntitle: Test Page\n---\n\n# Test Page\n\nBody content.",
        })
        results = find_relevant_pages(
            "test",
            wiki_dir=wiki / "wikis",
        )
        assert len(results) == 1
        page = results[0]
        assert "title" in page
        assert "body" in page
        assert "path" in page
        assert "score" in page

    def test_strips_frontmatter(self, tmp_path):
        wiki = self._setup_wiki(tmp_path, {
            "page": "---\ntitle: Test\nsources:\n  - x.md\n---\n\n# Test\n\nBody text.",
        })
        results = find_relevant_pages(
            "test",
            wiki_dir=wiki / "wikis",
        )
        assert len(results) == 1
        assert "sources" not in results[0]["body"]

    def test_empty_query(self, tmp_path):
        results = find_relevant_pages("", wiki_dir=tmp_path / "nope")
        assert results == []

    def test_stop_word_only_query(self, tmp_path):
        results = find_relevant_pages("the a an is", wiki_dir=None)
        assert results == []


# ── format_retrieval_context ─────────────────────────────────────────


class TestFormatRetrievalContext:
    def test_empty(self):
        assert format_retrieval_context([]) == ""

    def test_formats_pages(self):
        pages = [
            {
                "title": "Testing",
                "body": "How to test code.",
                "path": "/path/to/testing.md",
                "score": "15",
            },
        ]
        result = format_retrieval_context(pages)
        assert "Testing" in result
        assert "score: 15" in result
        assert "How to test code" in result

    def test_truncates_at_max_chars(self):
        pages = [
            {"title": "Page 1", "body": "x" * 2000, "path": "/p1.md", "score": "10"},
            {"title": "Page 2", "body": "y" * 2000, "path": "/p2.md", "score": "5"},
        ]
        result = format_retrieval_context(pages, max_chars=1500)
        assert len(result) <= 1500 + 30  # small tolerance for truncation marker

    def test_limits_per_page_body(self):
        pages = [
            {"title": "Long", "body": "A" * 2000, "path": "/long.md", "score": "1"},
        ]
        result = format_retrieval_context(pages)
        # Body should be capped at 800 chars per page
        assert "truncated" in result
