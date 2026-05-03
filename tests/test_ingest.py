"""Tests for ikki.wiki.ingest — incremental pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from ikki.wiki.compile import MergeDecision
from ikki.wiki.hash import hash_sources, save_hash_store
from ikki.wiki.ingest import IngestResult, Ingestor
from ikki.wiki.scanner import SourceEntry


def _make_entry(filename: str, content: str) -> SourceEntry:
    return SourceEntry(path=Path(filename), content=content, filename=filename)


# ── IngestResult ─────────────────────────────────────────────────────


class TestIngestResult:
    def test_success_by_default(self):
        result = IngestResult()
        assert result.success is True

    def test_failure_when_error(self):
        result = IngestResult(error="boom")
        assert result.success is False

    def test_empty_result(self):
        result = IngestResult()
        assert result.sources_scanned == 0
        assert result.pages_written == 0
        assert result.pages == {}
        assert result.orphan_pages_deleted == 0
        assert result.pages_merged == 0

    def test_diff_field(self):
        result = IngestResult(diff="fake_diff")
        assert result.diff == "fake_diff"


# ── Ingestor.helpers ─────────────────────────────────────────────────


class TestIngestorHelpers:
    def _make_ingestor(self, tmp_path):
        with patch("ikki.wiki.ingest.Config.load"):
            return Ingestor(
                source_dir=tmp_path / "src",
                output_dir=tmp_path / "wiki",
            )

    def test_hash_store_path(self, tmp_path):
        ing = self._make_ingestor(tmp_path)
        path = ing._hash_store_path()
        assert path.name == ".wiki-hashes.json"
        assert str(tmp_path) in str(path)

    def test_delete_orphan_empty(self, tmp_path):
        ing = self._make_ingestor(tmp_path)
        deleted = ing._delete_orphan_pages([])
        assert deleted == []

    def test_delete_orphan_no_wiki_dir(self, tmp_path):
        ing = self._make_ingestor(tmp_path)
        deleted = ing._delete_orphan_pages(["gone.md"])
        assert deleted == []

    def test_delete_orphan_finds_match(self, tmp_path):
        ing = self._make_ingestor(tmp_path)
        wiki_dir = tmp_path / "wiki" / "wikis"
        wiki_dir.mkdir(parents=True)
        # Page references old.md in frontmatter
        (wiki_dir / "old.md").write_text(
            "---\ntitle: Old Page\nsources:\n  - old.md\n---\n\n# Old Page\n\nGone."
        )
        (wiki_dir / "keep.md").write_text(
            "---\ntitle: Keep Page\nsources:\n  - new.md\n---\n\n# Keep Page\n\nStay."
        )
        deleted = ing._delete_orphan_pages(["old.md"])
        assert len(deleted) == 1
        assert deleted[0].name == "old.md"
        assert (wiki_dir / "keep.md").is_file()


# ── Ingestor.full (non-incremental) ──────────────────────────────────


class TestIngestorFull:
    def _make_ingestor(self, tmp_path):
        with patch("ikki.wiki.ingest.Config.load"):
            return Ingestor(
                source_dir=tmp_path / "src",
                output_dir=tmp_path / "wiki",
            )

    def test_full_run_no_sources(self, tmp_path):
        src = tmp_path / "src"
        src.mkdir()
        ing = self._make_ingestor(tmp_path)
        result = ing.run()
        assert result.sources_scanned == 0
        assert result.pages_written == 0
        assert result.success

    def test_full_run_returns_result(self, tmp_path):
        src = tmp_path / "src"
        src.mkdir()
        (src / "test.md").write_text("# Test\n\nContent.")
        ing = self._make_ingestor(tmp_path)

        # Mock compile_wiki to avoid LLM call
        ing.compile_wiki = MagicMock(return_value={"test": "---\ntitle: Test\n---\n\n# Test"})
        ing.write_pages = MagicMock(return_value=[tmp_path / "wiki" / "wikis" / "test.md"])

        result = ing.run(incremental=False)
        assert result.success
        assert ing.compile_wiki.called
        assert ing.write_pages.called


# ── Ingestor.incremental ─────────────────────────────────────────────


class TestIngestorIncremental:
    def _make_ingestor(self, tmp_path):
        with patch("ikki.wiki.ingest.Config.load"):
            return Ingestor(
                source_dir=tmp_path / "src",
                output_dir=tmp_path / "wiki",
            )

    def test_first_run_creates_hash_store(self, tmp_path):
        src = tmp_path / "src"
        src.mkdir()
        (src / "a.md").write_text("# A")
        ing = self._make_ingestor(tmp_path)
        ing.compile_wiki_merge = MagicMock(return_value={"a": ("create", "---\ntitle: A\n---\n\n# A")})
        ing.write_pages = MagicMock(return_value=[tmp_path / "wiki" / "wikis" / "a.md"])

        result = ing.run(incremental=True)
        assert result.success
        assert ing.compile_wiki_merge.called

    def test_second_run_no_changes_skips_compile(self, tmp_path):
        src = tmp_path / "src"
        src.mkdir()
        (src / "a.md").write_text("# A")

        # Seed hash store
        sources = [_make_entry("a.md", "# A")]
        hash_path = tmp_path / "wiki" / ".wiki-hashes.json"
        tmp_path.mkdir(exist_ok=True)
        save_hash_store(hash_path, {"sources": hash_sources(sources), "pages": {}})

        ing = self._make_ingestor(tmp_path)
        ing.compile_wiki_merge = MagicMock()

        result = ing.run(incremental=True)
        assert result.success
        assert not ing.compile_wiki_merge.called  # No changes → skip
        assert result.pages_written == 0

    def test_modified_source_triggers_compile(self, tmp_path):
        src = tmp_path / "src"
        src.mkdir()

        # Seed with old hash
        old_sources = [_make_entry("a.md", "# A old")]
        hash_path = tmp_path / "wiki" / ".wiki-hashes.json"
        tmp_path.mkdir(exist_ok=True)
        save_hash_store(hash_path, {"sources": hash_sources(old_sources), "pages": {}})

        # Write new content
        (src / "a.md").write_text("# A new content")

        ing = self._make_ingestor(tmp_path)
        ing.compile_wiki_merge = MagicMock(return_value={"a": ("update", "---\ntitle: A\n---\n\n# A new")})
        ing.write_pages = MagicMock(return_value=[tmp_path / "wiki" / "wikis" / "a.md"])

        result = ing.run(incremental=True)
        assert result.success
        assert ing.compile_wiki_merge.called

    def test_removed_source_deletes_orphan(self, tmp_path):
        src = tmp_path / "src"
        src.mkdir()

        # Seed with two pages
        old_sources = [_make_entry("a.md", "# A"), _make_entry("b.md", "# B")]
        hash_path = tmp_path / "wiki" / ".wiki-hashes.json"
        save_hash_store(hash_path, {"sources": hash_sources(old_sources), "pages": {}})

        # Create orphan page
        wiki_dir = tmp_path / "wiki" / "wikis"
        wiki_dir.mkdir(parents=True)
        (wiki_dir / "b.md").write_text(
            "---\ntitle: B\nsources:\n  - b.md\n---\n\n# B\n\nOld stuff."
        )

        # a.md still exists, b.md removed
        (src / "a.md").write_text("# A")

        ing = self._make_ingestor(tmp_path)
        ing.compile_wiki_merge = MagicMock(return_value={"a": ("update", "---\ntitle: A\n---\n\n# A")})
        ing.write_pages = MagicMock(return_value=[tmp_path / "wiki" / "wikis" / "a.md"])

        result = ing.run(incremental=True)
        assert result.success
        assert result.orphan_pages_deleted == 1
        assert not (wiki_dir / "b.md").is_file()


# ── Ingestor.run dispatch ────────────────────────────────────────────


class TestRunDispatch:
    def test_dispatch_full_by_default(self, tmp_path):
        with patch("ikki.wiki.ingest.Config.load"):
            ing = Ingestor(source_dir=tmp_path, output_dir=tmp_path / "wiki")
        ing._run_full = MagicMock(return_value=IngestResult())
        ing._run_incremental = MagicMock(return_value=IngestResult())
        ing.run()
        assert ing._run_full.called
        assert not ing._run_incremental.called

    def test_dispatch_incremental_when_requested(self, tmp_path):
        with patch("ikki.wiki.ingest.Config.load"):
            ing = Ingestor(source_dir=tmp_path, output_dir=tmp_path / "wiki")
        ing._run_full = MagicMock(return_value=IngestResult())
        ing._run_incremental = MagicMock(return_value=IngestResult())
        ing.run(incremental=True)
        assert not ing._run_full.called
        assert ing._run_incremental.called
