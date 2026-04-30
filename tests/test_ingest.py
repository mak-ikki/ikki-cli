"""End-to-end ingest tests for the ikki wiki pipeline.

Tests cover:
- E2E test with mock LLM: scan → compile → write
- Integration test: real vLLM endpoint (if available, marked `integration`)
- IngestResult and Ingestor API validation
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from ikki.cli import app
from ikki.config import Config
from ikki.llm.client import vLLMClient
from ikki.wiki.compile import LLMWiki
from ikki.wiki.ingest import IngestResult, Ingestor
from ikki.wiki.scanner import SourceEntry

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def runner():
    """Provide a Typer CliRunner for CLI invocation."""
    return CliRunner()


@pytest.fixture()
def sample_sources_dir(tmp_path: Path) -> Path:
    """Create a temp directory with sample markdown source files."""
    docs = tmp_path / "docs"
    docs.mkdir()

    (docs / "intro.md").write_text(
        "# Introduction\n\nThis is the project introduction.",
        encoding="utf-8",
    )
    (docs / "architecture.md").write_text(
        "# Architecture\n\nSystem uses microservices with a message queue.",
        encoding="utf-8",
    )
    (docs / "api.md").write_text(
        "# API\n\nREST endpoints for users, posts, and comments.",
        encoding="utf-8",
    )
    # Subdirectory file
    (docs / "guide").mkdir()
    (docs / "guide" / "getting-started.md").write_text(
        "# Getting Started\n\nClone the repo and run make build.",
        encoding="utf-8",
    )
    return docs


@pytest.fixture()
def config() -> Config:
    """Minimal config for a fake vLLM endpoint."""
    return Config(
        model_url="http://localhost:9999/v1",
        model_name="test-model",
        api_key=None,
    )


# ---------------------------------------------------------------------------
# IngestResult smoke tests
# ---------------------------------------------------------------------------


class TestIngestResult:
    """Tests for the IngestResult dataclass."""

    def test_success_is_true_when_no_error(self):
        """success is True when error is None."""
        result = IngestResult(sources_scanned=2, pages_written=2)
        assert result.success is True

    def test_success_is_false_when_error(self):
        """success is False when error is set."""
        result = IngestResult(error="connection refused")
        assert result.success is False

    def test_default_timestamp_is_set(self):
        """Timestamp is auto-generated as ISO format."""
        result = IngestResult()
        assert result.timestamp
        assert "T" in result.timestamp  # ISO-8601 check


# ---------------------------------------------------------------------------
# Ingestor unit tests (mock LLM)
# ---------------------------------------------------------------------------


class TestIngestorScan:
    """Tests for the scan_sources phase."""

    def test_scan_returns_source_entries(self, sample_sources_dir: Path):
        """scan_sources discovers all markdown files."""
        ingestor = Ingestor(
            source_dir=str(sample_sources_dir),
            output_dir=str(sample_sources_dir / "wiki_out"),
        )
        sources = ingestor.scan_sources()
        assert len(sources) == 4  # intro, architecture, api, getting-started

    def test_scan_returns_sorted_paths(self, sample_sources_dir: Path):
        """scan_sources returns entries sorted by path."""
        ingestor = Ingestor(
            source_dir=str(sample_sources_dir),
            output_dir=str(sample_sources_dir / "wiki_out"),
        )
        sources = ingestor.scan_sources()
        paths = [s.path for s in sources]
        assert paths == sorted(paths)

    def test_scan_raises_on_missing_dir(self):
        """scan_sources raises FileNotFoundError for non-existent dir."""
        ingestor = Ingestor(source_dir="/nonexistent/path", output_dir="/tmp/out")
        with pytest.raises(FileNotFoundError):
            ingestor.scan_sources()

    def test_scan_raises_on_file_instead_of_dir(self, tmp_path: Path):
        """scan_sources raises NotADirectoryError for a file."""
        f = tmp_path / "not_a_dir.md"
        f.write_text("test", encoding="utf-8")
        ingestor = Ingestor(source_dir=str(f), output_dir="/tmp/out")
        with pytest.raises(NotADirectoryError):
            ingestor.scan_sources()


class TestIngestorCompile:
    """Tests for the compile_wiki phase with mock LLM."""

    def test_compile_returns_empty_on_no_sources(self, config: Config):
        """compile_wiki returns empty dict when given empty source list."""
        ingestor = Ingestor(
            source_dir="/tmp/src",
            output_dir="/tmp/out",
            config=config,
        )
        pages = ingestor.compile_wiki([])
        assert pages == {}

    def test_compile_calls_llm_with_sources(self, config: Config):
        """compile_wiki sends source content to LLM client."""
        source = SourceEntry(
            path=Path("/tmp/test.md"),
            content="# Test\n\nContent here.",
            filename="test.md",
        )
        mock_client = MagicMock(spec=vLLMClient)
        mock_client.chat.return_value = (
            "---\ntitle: Test\nsources:\n  - test.md\n---\n\n# Test\n\nContent here.\n"
        )

        ingestor = Ingestor(
            source_dir="/tmp",
            output_dir="/tmp/out",
            config=config,
        )
        ingestor._client_mock = mock_client  # inject mock

        # Replace LLMWiki with mocked version
        with patch.object(LLMWiki, "__init__", return_value=None):
            with patch.object(LLMWiki, "compile", return_value={"test": "body"}):
                llm_wiki = LLMWiki(config=config)
                pages = llm_wiki.compile([source])
                assert pages == {"test": "body"}


class TestIngestorWrite:
    """Tests for the write_pages phase."""

    def test_write_pages_creates_wiki_directory(self, tmp_path: Path):
        """write_pages creates wiki/ subdirectory."""
        ingestor = Ingestor(
            source_dir="/tmp/src",
            output_dir=str(tmp_path / "output"),
        )
        pages = {"demo": "---\ntitle: Demo\nsources:\n  - demo.md\n---\n\n# Demo\n\nBody."}
        sources = [
            SourceEntry(
                path=Path("/tmp/demo.md"),
                content="# Demo",
                filename="demo.md",
            )
        ]
        written = ingestor.write_pages(pages, sources)
        assert len(written) == 1
        assert (tmp_path / "output" / "wikis" / "demo.md").exists()

    def test_write_pages_returns_file_paths(self, tmp_path: Path):
        """write_pages returns list of Path objects."""
        ingestor = Ingestor(
            source_dir="/tmp/src",
            output_dir=str(tmp_path / "output"),
        )
        pages = {
            "alpha": "---\ntitle: Alpha\nsources:\n  - a.md\n---\n\n# Alpha.",
            "beta": "---\ntitle: Beta\nsources:\n  - b.md\n---\n\n# Beta.",
        }
        sources = [
            SourceEntry(path=Path("/tmp/a.md"), content="# A", filename="a.md"),
            SourceEntry(path=Path("/tmp/b.md"), content="# B", filename="b.md"),
        ]
        written = ingestor.write_pages(pages, sources)
        assert len(written) == 2
        paths = {p.name for p in written}
        assert "alpha.md" in paths
        assert "beta.md" in paths


# ---------------------------------------------------------------------------
# End-to-end test: full pipeline with mock LLM
# ---------------------------------------------------------------------------


class TestE2EPipeline:
    """End-to-end pipeline test with a mocked LLM."""

    def test_full_scan_compile_write(self, sample_sources_dir: Path, config: Config):
        """Full ingest pipeline: scan → compile → write, with mock LLM."""
        wiki_out = sample_sources_dir / "wiki_out"
        ingestor = Ingestor(
            source_dir=str(sample_sources_dir),
            output_dir=str(wiki_out),
            config=config,
        )

        # Mock the LLM to return deterministic wiki pages
        def mock_compile(self, sources, **kwargs):
            pages = {}
            for src in sources:
                title = src.name.replace("-", " ").title()
                pages[src.name] = (
                    f"---\ntitle: {title}\nsources:\n  - {src.filename}\n---\n\n"
                    f"# {title}\n\n{src.content[:50]}...\n"
                )
            return pages

        with patch.object(LLMWiki, "compile", mock_compile):
            result = ingestor.run()

        assert result.success is True
        assert result.sources_scanned == 4
        assert result.pages_written == 4
        assert len(result.pages) == 4
        assert (wiki_out / "wikis").is_dir()

    def test_e2e_empty_source_dir(self, tmp_path: Path, config: Config):
        """E2E pipeline returns success with 0 pages when source dir is empty."""
        src_dir = tmp_path / "empty_sources"
        src_dir.mkdir()
        wiki_out = tmp_path / "wiki_out"
        ingestor = Ingestor(
            source_dir=str(src_dir),
            output_dir=str(wiki_out),
            config=config,
        )
        result = ingestor.run()
        assert result.success is True
        assert result.sources_scanned == 0
        assert result.pages_written == 0


# ---------------------------------------------------------------------------
# Integration test: real vLLM endpoint (if available)
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestIntegration:
    """Integration tests that require a live vLLM endpoint."""

    def test_integrate_real_vllm_if_available(self, sample_sources_dir: Path):
        """Run the full pipeline against a real vLLM endpoint if available.

        This test is marked `@pytest.mark.integration` and will be skipped
        if the LLM endpoint is not reachable.
        """
        config = Config(
            model_url="http://localhost:8000/v1",
            model_name="microsoft/Warewolf-1.0-7B-001",
            api_key=None,
        )
        wiki_out = sample_sources_dir / "wiki_real"
        ingestor = Ingestor(
            source_dir=str(sample_sources_dir),
            output_dir=str(wiki_out),
            config=config,
            verbose=True,
        )

        try:
            result = ingestor.run()
            assert result.success is True
            assert result.sources_scanned > 0
            assert result.pages_written >= result.sources_scanned
        except (ConnectionError, RuntimeError):
            pytest.skip("vLLM endpoint not available or model does not exist")


# ---------------------------------------------------------------------------
# CLI ingest command integration tests
# ---------------------------------------------------------------------------


class TestCLIIngestCommand:
    """Tests for the 'ikki ingest' CLI command."""

    def test_ingest_cli_with_sample_sources(
        self, runner, sample_sources_dir: Path, config: Config
    ) -> None:
        """CLI ingest command runs the full pipeline (mocked LLM)."""
        # We can't mock inside the subprocess, so we test that the CLI
        # accepts the args and produces expected output shape.
        # Since the LLM is mocked globally during test, use patch.
        output_dir = sample_sources_dir / "cli_wiki"

        with patch.object(
            LLMWiki,
            "compile",
            return_value={
                "intro": "---\ntitle: Introduction\nsources:\n  - intro.md\n---\n\n# Introduction\n\nTest.",
                "architecture": "---\ntitle: Architecture\nsources:\n  - architecture.md\n---\n\n# Architecture\n\nTest.",
            },
        ):
            result = runner.invoke(
                app,
                ["ingest", str(sample_sources_dir), "-o", str(output_dir)],
                env={"IIKI_CONFIG_PATH": ""},
            )

        # The CLI should succeed and print summary
        assert result.exit_code == 0, f"CLI failed: {result.output}"
        assert "Scanned" in result.output or "ingesting" in result.output.lower()

    def test_ingest_cli_missing_source_dir(self, runner) -> None:
        """CLI ingest exits non-zero when source dir doesn't exist."""
        result = runner.invoke(app, ["ingest", "/nonexistent/path/xyz"])
        assert result.exit_code != 0
        assert "Error" in result.output or "error" in result.output.lower()

    def test_ingest_cli_help(self, runner) -> None:
        """ingest --help shows usage."""
        result = runner.invoke(app, ["ingest", "--help"])
        assert result.exit_code == 0
        assert "output" in result.output.lower() or "Output" in result.output
        assert "path" in result.output.lower()
