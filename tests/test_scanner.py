"""Tests for the source markdown file scanner (ikki/wiki/scanner.py)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from ikki.wiki.scanner import SourceEntry, scan_directory


@pytest.fixture
def tmp_md_dir() -> Path:
    """Create a temporary directory with a few .md files for testing."""
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        (root / "intro.md").write_text("# Intro\n\nHello world.", encoding="utf-8")
        subdir = root / "guide"
        subdir.mkdir()
        (subdir / "usage.md").write_text("# Usage\n\nRun usage.", encoding="utf-8")
        deep = subdir / "advanced"
        deep.mkdir()
        (deep / "tips.md").write_text("# Tips\n\nBe careful.", encoding="utf-8")
        (root / "readme.txt").write_text("not markdown", encoding="utf-8")
        (root / "notes.markdown").write_text("# Notes\n\nMisc.", encoding="utf-8")
        yield root


class TestScanEmptyDirectory:
    def test_empty_dir_returns_empty_list(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            result = scan_directory(tmpdir)
            assert result == []

    def test_empty_dir_is_empty_list_instance(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            result = scan_directory(tmpdir)
            assert isinstance(result, list)


class TestScanWithFiles:
    def test_finds_single_file(self, tmp_md_dir: Path) -> None:
        result = scan_directory(tmp_md_dir)
        names = {e.filename for e in result}
        assert "intro.md" in names

    def test_finds_markdown_extension(self, tmp_md_dir: Path) -> None:
        result = scan_directory(tmp_md_dir)
        names = {e.filename for e in result}
        assert "notes.markdown" in names

    def test_returns_correct_content(self, tmp_md_dir: Path) -> None:
        result = scan_directory(tmp_md_dir)
        intro = next(e for e in result if e.filename == "intro.md")
        assert intro.content == "# Intro\n\nHello world."

    def test_returns_correct_filename(self, tmp_md_dir: Path) -> None:
        result = scan_directory(tmp_md_dir)
        intro = next(e for e in result if e.filename == "intro.md")
        assert intro.filename == "intro.md"

    def test_returns_correct_path(self, tmp_md_dir: Path) -> None:
        result = scan_directory(tmp_md_dir)
        intro = next(e for e in result if e.filename == "intro.md")
        assert intro.path.is_absolute()
        assert intro.path.exists()

    def test_skips_non_markdown_files(self, tmp_md_dir: Path) -> None:
        result = scan_directory(tmp_md_dir)
        names = {e.filename for e in result}
        assert "readme.txt" not in names


class TestRecursiveScan:
    def test_finds_nested_files(self, tmp_md_dir: Path) -> None:
        result = scan_directory(tmp_md_dir)
        names = {e.filename for e in result}
        assert "usage.md" in names
        assert "tips.md" in names

    def test_finds_deeply_nested_files(self, tmp_md_dir: Path) -> None:
        result = scan_directory(tmp_md_dir)
        tips = next(e for e in result if e.filename == "tips.md")
        assert "advanced" in str(tips.path)

    def test_source_entry_name_property(self, tmp_md_dir: Path) -> None:
        result = scan_directory(tmp_md_dir)
        intro = next(e for e in result if e.filename == "intro.md")
        assert intro.name == "intro"

    def test_source_entry_name_strips_markdown(self, tmp_md_dir: Path) -> None:
        result = scan_directory(tmp_md_dir)
        notes = next(e for e in result if e.filename == "notes.markdown")
        assert notes.name == "notes"


class TestSkipIgnored:
    def test_skips_pycache(self, tmp_md_dir: Path) -> None:
        pycache = tmp_md_dir / "__pycache__"
        pycache.mkdir()
        (pycache / "cache.md").write_text("# Cached", encoding="utf-8")
        result = scan_directory(tmp_md_dir)
        names = {e.filename for e in result}
        assert "cache.md" not in names

    def test_skips_git_dir(self, tmp_md_dir: Path) -> None:
        gitdir = tmp_md_dir / ".git"
        gitdir.mkdir()
        (gitdir / "config.md").write_text("# Git config", encoding="utf-8")
        result = scan_directory(tmp_md_dir)
        names = {e.filename for e in result}
        assert "config.md" not in names

    def test_skips_hidden_dirs(self, tmp_md_dir: Path) -> None:
        hidden = tmp_md_dir / ".secret"
        hidden.mkdir()
        (hidden / "secret.md").write_text("# Secrets", encoding="utf-8")
        result = scan_directory(tmp_md_dir)
        names = {e.filename for e in result}
        assert "secret.md" not in names


class TestErrorHandling:
    def test_nonexistent_directory(self) -> None:
        with pytest.raises(FileNotFoundError, match="Source directory not found"):
            scan_directory("/nonexistent/path/that/does/not/exist")

    def test_file_instead_of_directory(self, tmp_md_dir: Path) -> None:
        md_file = tmp_md_dir / "intro.md"
        assert md_file.is_file()
        with pytest.raises(NotADirectoryError, match="Not a directory"):
            scan_directory(md_file)


class TestSorting:
    def test_entries_are_sorted(self, tmp_md_dir: Path) -> None:
        result = scan_directory(tmp_md_dir)
        paths = [e.path for e in result]
        assert paths == sorted(paths)
