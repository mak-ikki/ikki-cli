"""Tests for ikki.wiki.doctor — wikilink validation and orphan detection."""

from __future__ import annotations

from pathlib import Path

import pytest

from ikki.wiki.doctor import (
    BrokenLink,
    WikiDoctorReport,
    _extract_links,
    _load_page_titles,
    _page_title_to_slug,
    find_orphan_pages,
    run_doctor,
    scan_wikilinks,
)


# ── Helpers ───────────────────────────────────────────────────────────


def _write_page(wiki_dir: Path, slug: str, title: str, body: str) -> None:
    """Write a wiki page with frontmatter to the test wiki dir."""
    file = wiki_dir / f"{slug}.md"
    file.write_text(f"---\ntitle: {title}\n---\n\n# {title}\n\n{body}")


# ── _page_title_to_slug ──────────────────────────────────────────────


class TestPageTitleToSlug:
    def test_simple(self):
        assert _page_title_to_slug("Testing Guide") == "testing-guide"

    def test_special_chars(self):
        assert _page_title_to_slug("Python 3.10 Tips!") == "python-3-10-tips"

    def test_multiple_spaces(self):
        assert _page_title_to_slug("A    B") == "a-b"

    def test_numbers(self):
        assert _page_title_to_slug("Page 1") == "page-1"


# ── _extract_links ───────────────────────────────────────────────────


class TestExtractLinks:
    def test_single_link(self):
        links = _extract_links("See [[Testing Guide]] for more.")
        assert links == ["Testing Guide"]

    def test_multiple_links(self):
        links = _extract_links("[[A]] and [[B]] and [[C]]")
        assert links == ["A", "B", "C"]

    def test_no_links(self):
        links = _extract_links("No links here.")
        assert links == []

    def test_link_with_spaces(self):
        links = _extract_links("[[My Page Name]]")
        assert links == ["My Page Name"]


# ── _load_page_titles ────────────────────────────────────────────────


class TestLoadPageTitles:
    def _setup(self, tmp_path):
        return tmp_path / "wiki" / "wikis"

    def test_nonexistent_dir(self, tmp_path):
        result = _load_page_titles(tmp_path / "nope")
        assert result == {}

    def test_empty_dir(self, tmp_path):
        wiki = self._setup(tmp_path)
        wiki.mkdir(parents=True)
        result = _load_page_titles(wiki)
        assert result == {}

    def test_loads_from_frontmatter(self, tmp_path):
        wiki = self._setup(tmp_path)
        wiki.mkdir(parents=True)
        _write_page(wiki, "testing", "Testing Guide", "Body text.")
        result = _load_page_titles(wiki)
        assert "testing-guide" in result
        assert result["testing-guide"] == "Testing Guide"

    def test_fallback_to_h1(self, tmp_path):
        wiki = self._setup(tmp_path)
        wiki.mkdir(parents=True)
        (wiki / "no-fm.md").write_text("# My Page\n\nBody.")
        result = _load_page_titles(wiki)
        assert "my-page" in result

    def test_fallback_to_filename(self, tmp_path):
        wiki = self._setup(tmp_path)
        wiki.mkdir(parents=True)
        (wiki / "bare.md").write_text("No headings at all.")
        result = _load_page_titles(wiki)
        assert "bare" in result


# ── scan_wikilinks ───────────────────────────────────────────────────


class TestScanWikilinks:
    def _setup(self, tmp_path):
        return tmp_path / "wiki" / "wikis"

    def test_no_broken_links(self, tmp_path):
        wiki = self._setup(tmp_path)
        wiki.mkdir(parents=True)
        _write_page(wiki, "testing", "Testing Guide", "See [[Setup Guide]].")
        _write_page(wiki, "setup", "Setup Guide", "About setup.")
        broken = scan_wikilinks(wiki)
        assert broken == []

    def test_detects_broken_links(self, tmp_path):
        wiki = self._setup(tmp_path)
        wiki.mkdir(parents=True)
        _write_page(wiki, "testing", "Testing Guide", "See [[Nonexistent Page]].")
        broken = scan_wikilinks(wiki)
        assert len(broken) == 1
        assert broken[0].link == "Nonexistent Page"
        assert broken[0].page == "testing.md"

    def test_multiple_broken_links(self, tmp_path):
        wiki = self._setup(tmp_path)
        wiki.mkdir(parents=True)
        _write_page(wiki, "page", "Main Page", "Links: [[Page Alpha]], [[Beta]], [[Gamma]]")
        _write_page(wiki, "page-alpha", "Page Alpha", "Alpha body.")
        # Beta and Gamma don't exist
        broken = scan_wikilinks(wiki)
        assert len(broken) == 2
        assert {bl.link for bl in broken} == {"Beta", "Gamma"}

    def test_empty_wiki(self, tmp_path):
        wiki = self._setup(tmp_path)
        wiki.mkdir(parents=True)
        broken = scan_wikilinks(wiki)
        assert broken == []

    def test_nonexistent_wiki(self, tmp_path):
        broken = scan_wikilinks(tmp_path / "nope")
        assert broken == []


# ── find_orphan_pages ────────────────────────────────────────────────


class TestFindOrphanPages:
    def _setup(self, tmp_path):
        return tmp_path / "wiki" / "wikis"

    def test_no_orphans_when_linked(self, tmp_path):
        wiki = self._setup(tmp_path)
        wiki.mkdir(parents=True)
        _write_page(wiki, "home", "Home", "Links to [[Getting Started]] and [[API]].")
        _write_page(wiki, "getting-started", "Getting Started", "Back to [[Home]].")
        _write_page(wiki, "api", "API", "Back to [[Home]].")
        orphans = find_orphan_pages(wiki)
        assert orphans == []

    def test_detects_orphans(self, tmp_path):
        wiki = self._setup(tmp_path)
        wiki.mkdir(parents=True)
        _write_page(wiki, "home", "Home", "Links to [[API]].")
        _write_page(wiki, "api", "API", "Back to [[Home]].")
        _write_page(wiki, "orphan", "Lonely Page", "Nobody links to me.")
        orphans = find_orphan_pages(wiki)
        assert "lonely-page" in orphans

    def test_empty_wiki(self, tmp_path):
        wiki = self._setup(tmp_path)
        wiki.mkdir(parents=True)
        orphans = find_orphan_pages(wiki)
        assert orphans == []

    def test_single_page_is_orphan(self, tmp_path):
        wiki = self._setup(tmp_path)
        wiki.mkdir(parents=True)
        _write_page(wiki, "lone", "Lone Page", "I'm alone.")
        orphans = find_orphan_pages(wiki)
        assert "lone-page" in orphans


# ── run_doctor ───────────────────────────────────────────────────────


class TestRunDoctor:
    def _setup(self, tmp_path):
        return tmp_path / "wiki" / "wikis"

    def test_healthy_wiki(self, tmp_path):
        wiki = self._setup(tmp_path)
        wiki.mkdir(parents=True)
        _write_page(wiki, "home", "Home", "See [[API]] and [[Testing]].")
        _write_page(wiki, "api", "API", "Back to [[Home]].")
        _write_page(wiki, "testing", "Testing", "Back to [[Home]].")
        report = run_doctor(wiki)
        assert report.total_pages == 3
        assert report.broken_links == []
        assert report.orphan_pages == []
        assert not report.has_issues

    def test_broken_links(self, tmp_path):
        wiki = self._setup(tmp_path)
        wiki.mkdir(parents=True)
        _write_page(wiki, "page", "Page", "See [[Gone]].")
        report = run_doctor(wiki)
        assert report.has_issues
        assert len(report.broken_links) == 1
        assert report.broken_links[0].link == "Gone"

    def test_orphans(self, tmp_path):
        wiki = self._setup(tmp_path)
        wiki.mkdir(parents=True)
        _write_page(wiki, "home", "Home", "See [[API]].")
        _write_page(wiki, "api", "API", "Back to [[Home]].")
        _write_page(wiki, "lost", "Lost Page", "Nobody knows me.")
        report = run_doctor(wiki)
        assert report.has_issues
        assert "lost-page" in report.orphan_pages

    def test_summary_output(self, tmp_path):
        wiki = self._setup(tmp_path)
        wiki.mkdir(parents=True)
        _write_page(wiki, "home", "Home", "No links.")
        report = run_doctor(wiki)
        summary = report.summary()
        assert "Wiki Doctor Report" in summary
        assert f"{report.total_pages}" in summary


# ── WikiDoctorReport ─────────────────────────────────────────────────


class TestWikiDoctorReport:
    def test_has_issues_false(self):
        report = WikiDoctorReport()
        assert not report.has_issues

    def test_has_issues_broken(self):
        report = WikiDoctorReport(broken_links=[BrokenLink("a.md", "X", "x")])
        assert report.has_issues

    def test_has_issues_orphans(self):
        report = WikiDoctorReport(orphan_pages=["orphan"])
        assert report.has_issues

    def test_summary_mentions_healthy(self):
        report = WikiDoctorReport(total_pages=5, total_links=10)
        summary = report.summary()
        assert "healthy" in summary.lower()

    def test_summary_mentions_broken(self):
        report = WikiDoctorReport(
            broken_links=[BrokenLink("a.md", "Broken", "broken")],
        )
        summary = report.summary()
        assert "Broken" in summary
        assert "Broken Link" in summary
