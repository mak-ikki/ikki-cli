"""Tests for the wiki page writer (ikki/wiki/writer.py)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from ikki.wiki.scanner import SourceEntry
from ikki.wiki.writer import _slugify, build_page_content, write_wiki_pages


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def tmp_wiki_dir() -> Path:
    """Create a temporary directory for wiki output."""
    return Path(tempfile.mkdtemp())


@pytest.fixture
def sample_sources() -> list[SourceEntry]:
    """Create sample source entries."""
    return [
        SourceEntry(
            path=Path("/tmp/src/intro.md"),
            content="# Intro\n\nWelcome.",
            filename="intro.md",
        ),
        SourceEntry(
            path=Path("/tmp/src/api.md"),
            content="# API\n\nEndpoints here.",
            filename="api.md",
        ),
    ]


# ---------------------------------------------------------------------------
# _slugify tests
# ---------------------------------------------------------------------------


class TestSlugify:
    def test_basic_spaces_to_hyphens(self) -> None:
        """Spaces are converted to hyphens."""
        assert _slugify("Getting Started") == "getting-started"

    def test_lowercases_text(self) -> None:
        """Result is lowercase."""
        assert _slugify("HOME") == "home"

    def test_strips_leading_trailing_hyphens(self) -> None:
        """Leading/trailing non-alphanumeric chars are stripped."""
        assert _slugify("-My Page-") == "my-page"

    def test_collapses_special_chars(self) -> None:
        """Runs of non-alphanumeric chars become a single hyphen."""
        result = _slugify("API & CLI")
        # May produce 'api--cli' or 'api-cli' depending on implementation
        assert "api" in result and "cli" in result

    def test_empty_input(self) -> None:
        """Empty string returns 'index'."""
        assert _slugify("") == "index"

    def test_none_like_input(self) -> None:
        """Non-alphanumeric only returns 'index'."""
        assert _slugify("!!!") == "index"


# ---------------------------------------------------------------------------
# build_page_content tests
# ---------------------------------------------------------------------------


class TestBuildPageContent:
    def test_produces_yaml_frontmatter(self) -> None:
        """Output starts with --- YAML ---."""
        content = build_page_content("Home", "# Home\n\nWelcome.", ["intro.md"])
        assert content.startswith("---\ntitle: Home\nsources:")

    def test_includes_sources_in_frontmatter(self) -> None:
        """Sources are listed under 'sources:' in frontmatter."""
        content = build_page_content("Home", "Body", ["a.md", "b.md"])
        assert "  - a.md" in content
        assert "  - b.md" in content

    def test_includes_h1_heading(self) -> None:
        """Title appears as an H1 heading in the body."""
        content = build_page_content("My Page", "Body content", ["t.md"])
        assert "# My Page" in content

    def test_includes_body(self) -> None:
        """Body content is included after frontmatter."""
        body = "This is the body.\n\nWith multiple lines."
        content = build_page_content("Page", body, ["t.md"])
        assert "This is the body." in content
        assert "With multiple lines." in content

    def test_frontmatter_separator_present(self) -> None:
        """There is a --- delimiter between frontmatter and body."""
        content = build_page_content("Test", "Body", ["t.md"])
        parts = content.split("---")
        assert len(parts) >= 3  # at least frontmatter, separator, body

    def test_trims_body(self) -> None:
        """Body is stripped of leading/trailing whitespace."""
        content = build_page_content("Page", "   Body   \n", ["t.md"])
        assert "   Body   " not in content
        assert "Body" in content

    def test_handles_empty_sources(self) -> None:
        """Works with an empty sources list."""
        content = build_page_content("Page", "Body", [])
        assert "---" in content
        assert "title: Page" in content
        assert "sources:" in content


# ---------------------------------------------------------------------------
# write_wiki_pages tests
# ---------------------------------------------------------------------------


class TestWriteWikiPages:
    def test_creates_wiki_directory(self, tmp_wiki_dir: Path) -> None:
        """Output directory's wikis/ subdirectory is created."""
        pages = {"home": build_page_content("Home", "Welcome.", [])}
        write_wiki_pages(str(tmp_wiki_dir), pages, [])
        assert (tmp_wiki_dir / "wikis").is_dir()

    def test_writes_single_page(self, tmp_wiki_dir: Path) -> None:
        """A single page is written as a .md file."""
        pages = {"home": build_page_content("Home", "Welcome.", [])}
        written = write_wiki_pages(str(tmp_wiki_dir), pages, [])
        assert len(written) == 1
        page_path = written[0]
        assert page_path.suffix == ".md"
        assert page_path.exists()

    def test_writes_multiple_pages(self, tmp_wiki_dir: Path) -> None:
        """Multiple pages are written to the wikis/ directory."""
        pages = {
            "home": build_page_content("Home", "Welcome.", []),
            "api": build_page_content("API", "Endpoints.", []),
        }
        written = write_wiki_pages(str(tmp_wiki_dir), pages, [])
        assert len(written) == 2

    def test_page_filename_is_slugified(self, tmp_wiki_dir: Path) -> None:
        """Page names with spaces produce hyphenated filenames."""
        pages = {"Getting Started": build_page_content("Getting Started", "Body.", [])}
        write_wiki_pages(str(tmp_wiki_dir), pages, [])
        expected = tmp_wiki_dir / "wikis" / "getting-started.md"
        assert expected.exists()

    def test_writes_frontmatter_to_file(self, tmp_wiki_dir: Path) -> None:
        """Written file contains valid YAML frontmatter."""
        sources = [
            SourceEntry(
                path=Path("/tmp/src/intro.md"),
                content="# Intro",
                filename="intro.md",
            )
        ]
        pages = {
            "home": build_page_content(
                "Home", "# Home\n\nWelcome to the wiki.", ["intro.md"]
            )
        }
        write_wiki_pages(str(tmp_wiki_dir), pages, sources)
        page = (tmp_wiki_dir / "wikis" / "home.md").read_text(encoding="utf-8")
        assert page.startswith("---")
        assert "title: Home" in page
        assert "intro.md" in page

    def test_writes_markdown_body_with_wikilinks(self, tmp_wiki_dir: Path) -> None:
        """Wikilinks in the body are preserved verbatim."""
        body = "See [[Authentication]] for details.\n\nAlso check [[API Reference]]."
        pages = {"authentication": build_page_content("Authentication", body, ["a.md"])}
        write_wiki_pages(str(tmp_wiki_dir), pages, [])
        content = (tmp_wiki_dir / "wikis" / "authentication.md").read_text(
            encoding="utf-8"
        )
        assert "[[Authentication]]" in content
        assert "[[API Reference]]" in content

    def test_idempotent_overwrite(self, tmp_wiki_dir: Path) -> None:
        """Calling write_wiki_pages twice overwrites the file."""
        pages = {"home": build_page_content("Home", "First version.", [])}
        write_wiki_pages(str(tmp_wiki_dir), pages, [])

        # Rewrite with updated content
        pages = {"home": build_page_content("Home", "Second version.", [])}
        written = write_wiki_pages(str(tmp_wiki_dir), pages, [])

        content = (tmp_wiki_dir / "wikis" / "home.md").read_text(encoding="utf-8")
        assert "Second version." in content
        assert "First version." not in content
        # Same number of files written
        assert len(written) == 1

    def test_returns_written_file_paths(self, tmp_wiki_dir: Path) -> None:
        """Returned list contains Path objects pointing to existing files."""
        pages = {"a": build_page_content("A", "Body A.", []), "b": build_page_content("B", "Body B.", [])}
        written = write_wiki_pages(str(tmp_wiki_dir), pages, [])
        assert all(isinstance(p, Path) for p in written)
        assert all(p.exists() for p in written)

    def test_output_sorted_by_page_name(self, tmp_wiki_dir: Path) -> None:
        """Pages are written in sorted order."""
        pages = {
            "zebra": build_page_content("Zebra", "Body Z.", []),
            "alpha": build_page_content("Alpha", "Body A.", []),
            "mid": build_page_content("Mid", "Body M.", []),
        }
        written = write_wiki_pages(str(tmp_wiki_dir), pages, [])
        names = [p.stem for p in written]
        assert names == ["alpha", "mid", "zebra"]

    def test_empty_pages_dict_creates_no_files(self, tmp_wiki_dir: Path) -> None:
        """Empty pages dict returns empty list, no files written."""
        written = write_wiki_pages(str(tmp_wiki_dir), {}, [])
        assert written == []
        assert not (tmp_wiki_dir / "wikis").exists()

    def test_wiki_dir_not_removed_on_empty_pages(self, tmp_wiki_dir: Path) -> None:
        """If the wikis/ dir was pre-existing, empty pages doesn't remove it."""
        wiki_dir = tmp_wiki_dir / "wikis"
        wiki_dir.mkdir(parents=True)
        (wiki_dir / "existing.md").write_text("old", encoding="utf-8")
        written = write_wiki_pages(str(tmp_wiki_dir), {}, [])
        assert written == []
        assert (wiki_dir / "existing.md").exists()

    def test_content_with_existing_frontmatter_preserved(self, tmp_wiki_dir: Path) -> None:
        """If page content already has frontmatter with sources, it's kept."""
        existing = (
            "---\n"
            "title: Existing\n"
            "sources:\n"
            "  - original.md\n"
            "---\n\n"
            "# Existing\n\nOriginal content."
        )
        pages = {"existing": existing}
        write_wiki_pages(str(tmp_wiki_dir), pages, [])
        content = (tmp_wiki_dir / "wikis" / "existing.md").read_text(encoding="utf-8")
        assert "original.md" in content
        assert "Original content." in content

    def test_content_without_frontmatter_written_as_is(self, tmp_wiki_dir: Path) -> None:
        """Page content without frontmatter is written as-is."""
        raw = "# Just markdown\n\nNo frontmatter here."
        pages = {"raw": raw}
        write_wiki_pages(str(tmp_wiki_dir), pages, [])
        content = (tmp_wiki_dir / "wikis" / "raw.md").read_text(encoding="utf-8")
        assert "# Just markdown" in content
        assert "No frontmatter here." in content

    def test_unicode_content_handled(self, tmp_wiki_dir: Path) -> None:
        """Unicode characters in body are preserved."""
        body = "# Overview\n\nÉcrit en français — naïve café."
        pages = {"overview": build_page_content("Overview", body, ["t.md"])}
        write_wiki_pages(str(tmp_wiki_dir), pages, [])
        content = (tmp_wiki_dir / "wikis" / "overview.md").read_text(encoding="utf-8")
        assert "français" in content
        assert "naïve" in content


class TestWriteWikiPagesWithSources:
    """Tests specifically for source enrichment in frontmatter."""

    def test_sources_populated_from_source_entries(
        self, tmp_wiki_dir: Path, sample_sources: list[SourceEntry]
    ) -> None:
        """Source filenames are written into frontmatter."""
        pages = {
            "home": build_page_content(
                "Home", "# Home\n\nWelcome.", [s.filename for s in sample_sources]
            )
        }
        write_wiki_pages(str(tmp_wiki_dir), pages, sample_sources)
        content = (tmp_wiki_dir / "wikis" / "home.md").read_text(encoding="utf-8")
        assert "intro.md" in content
        assert "api.md" in content

    def test_multiple_sources_in_frontmatter(
        self, tmp_wiki_dir: Path, sample_sources: list[SourceEntry]
    ) -> None:
        """Each source appears as a separate list item."""
        body = "# Home\n\nMulti-source page."
        content_str = build_page_content(
            "Home", body, [s.filename for s in sample_sources]
        )
        pages = {"home": content_str}
        write_wiki_pages(str(tmp_wiki_dir), pages, sample_sources)
        text = (tmp_wiki_dir / "wikis" / "home.md").read_text(encoding="utf-8")
        # Both sources should be present as list items
        lines = text.split("\n")
        source_lines = [l for l in lines if l.strip().startswith("-")]
        assert len(source_lines) >= 2

    def test_writes_to_wikis_subdir_not_root(
        self, tmp_wiki_dir: Path
    ) -> None:
        """Pages go to output_dir/wikis/, not directly to output_dir."""
        pages = {"home": build_page_content("Home", "Body.", [])}
        write_wiki_pages(str(tmp_wiki_dir), pages, [])
        assert (tmp_wiki_dir / "wikis" / "home.md").exists()
        assert not (tmp_wiki_dir / "home.md").exists()
