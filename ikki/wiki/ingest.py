"""End-to-end ingest orchestrator for the ikki wiki pipeline.

Wires together the three pipeline stages:
1. :func:`~ikki.wiki.scanner.scan_directory` — discover source files
2. :class:`~ikki.wiki.compile.LLMWiki` — compile sources into wiki pages
3. :func:`~ikki.wiki.writer.write_wiki_pages` — persist pages to disk

Usage as a library::

    from ikki.wiki.ingest import Ingestor
    ingestor = Ingestor(source_dir="docs/", output_dir="wiki/")
    result = ingestor.run()

Usage from CLI::

    ikki ingest /path/to/sources/

The Ingestor handles verbose logging, progress reporting, and error
propagation from the underlying pipeline stages.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ikki.config import Config
from ikki.wiki.compile import LLMWiki
from ikki.wiki.scanner import SourceEntry, scan_directory
from ikki.wiki.writer import write_wiki_pages

logger = logging.getLogger(__name__)


@dataclass
class IngestResult:
    """Result of a single ingest run.

    Attributes:
        sources_scanned: Number of source files discovered.
        pages_written: Number of wiki pages written to disk.
        output_dir: Path to the output directory where pages were written.
        pages: Mapping of page name → absolute path for each written page.
        sources: The full list of discovered :class:`SourceEntry` objects.
        timestamp: When this ingest run was performed (ISO-8601).
        error: Optional error message if the run failed.
    """

    sources_scanned: int = 0
    pages_written: int = 0
    output_dir: str = ""
    pages: dict[str, Path] = field(default_factory=dict)
    sources: list[SourceEntry] = field(default_factory=list)
    timestamp: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    error: str | None = None

    @property
    def success(self) -> bool:
        """True when the run completed without error."""
        return self.error is None


class Ingestor:
    """End-to-end wiki ingest pipeline orchestrator.

    Args:
        source_dir: Directory to scan for source markdown files.
        output_dir: Directory where wiki pages will be written.
        config: Configuration for the LLM client. Defaults to loading from
            the default config path.
        verbose: If True, set log level to DEBUG for detailed output.

    Example::

        ingestor = Ingestor(
            source_dir="docs/",
            output_dir="wiki/",
            verbose=True,
        )
        result = ingestor.run()
        if result.success:
            print(f"Written {result.pages_written} pages")
    """

    def __init__(
        self,
        source_dir: str | Path,
        output_dir: str | Path = "wiki",
        config: Config | None = None,
        verbose: bool = False,
    ) -> None:
        self.source_dir = Path(source_dir).resolve()
        self.output_dir = Path(output_dir).resolve()
        self.config = config or Config.load()
        self.verbose = verbose

        if self.verbose:
            logging.getLogger("ikki").setLevel(logging.DEBUG)

    def scan_sources(self) -> list[SourceEntry]:
        """Scan the source directory for markdown files.

        Returns:
            List of discovered :class:`SourceEntry` objects.

        Raises:
            FileNotFoundError: If the source directory does not exist.
            NotADirectoryError: If the source path is not a directory.
        """
        logger.info("Scanning source directory: %s", self.source_dir)
        sources = scan_directory(self.source_dir)
        logger.info("Found %d source file(s)", len(sources))
        return sources

    def compile_wiki(
        self,
        sources: list[SourceEntry],
        **kwargs: Any,
    ) -> dict[str, str]:
        """Compile source entries into wiki pages via the LLM.

        Args:
            sources: Source entries from :meth:`scan_sources`.
            **kwargs: Additional keyword arguments forwarded to
                :meth:`~ikki.wiki.compile.LLMWiki.compile`
                (e.g. ``max_tokens``, ``temperature``).

        Returns:
            Dictionary mapping page names to wiki page markdown content.
        """
        logger.info("Compiling wiki from %d source(s)", len(sources))
        llm_wiki = LLMWiki(config=self.config)
        pages = llm_wiki.compile(sources, **kwargs)
        logger.info("Compiled %d wiki page(s)", len(pages))
        return pages

    def write_pages(
        self,
        pages: dict[str, str],
        sources: list[SourceEntry],
    ) -> list[Path]:
        """Write compiled wiki pages to disk.

        Args:
            pages: Dictionary from :meth:`compile_wiki`.
            sources: Source entries from :meth:`scan_sources`.

        Returns:
            List of written :class:`Path` objects.
        """
        logger.info("Writing %d wiki page(s) to %s", len(pages), self.output_dir)
        written = write_wiki_pages(self.output_dir, pages, sources)
        return written

    def run(
        self,
        **compile_kwargs: Any,
    ) -> IngestResult:
        """Execute the full ingest pipeline: scan → compile → write.

        Args:
            **compile_kwargs: Additional keyword arguments forwarded to
                the LLM compile step (e.g. ``max_tokens``, ``temperature``).

        Returns:
            An :class:`IngestResult` summarizing the run outcome.
        """
        logger.info("Starting ingest from %s → %s", self.source_dir, self.output_dir)

        result = IngestResult(output_dir=str(self.output_dir))

        try:
            # Phase 1: Scan
            sources = self.scan_sources()
            result.sources = sources
            result.sources_scanned = len(sources)

            if not sources:
                logger.warning("No source files found; skipping compilation")
                return result

            # Phase 2: Compile
            pages = self.compile_wiki(sources, **compile_kwargs)

            # Phase 3: Write
            written = self.write_pages(pages, sources)
            result.pages_written = len(written)

            # Map page names to output paths
            wiki_dir = Path(self.output_dir) / "wikis"
            for page_name in pages:
                slug = page_name.lower()
                import re

                slug = re.sub(r"[^a-z0-9]+", "-", slug).strip("-")
                path = wiki_dir / f"{slug}.md"
                if path.exists():
                    result.pages[page_name] = path

            logger.info(
                "Ingest complete: %d sources → %d pages in %s",
                result.sources_scanned,
                result.pages_written,
                self.output_dir,
            )

        except (FileNotFoundError, NotADirectoryError):
            raise
        except Exception as exc:
            logger.error("Ingest failed: %s", exc, exc_info=True)
            result.error = str(exc)
            raise

        return result
