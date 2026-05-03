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
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ikki.config import Config
from ikki.wiki.compile import LLMWiki
from ikki.wiki.hash import (
    compute_diff,
    load_hash_store,
    save_hash_store,
    update_hash_store,
)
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
        diff: Source diff result (incremental mode only).
        orphan_pages_deleted: Number of orphan pages deleted (incremental).
        pages_merged: Number of pages merged (incremental).
    """

    sources_scanned: int = 0
    pages_written: int = 0
    output_dir: str = ""
    pages: dict[str, Path] = field(default_factory=dict)
    sources: list[SourceEntry] = field(default_factory=list)
    timestamp: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    error: str | None = None
    diff: Any = None  # SourceDiff — imported lazily to avoid circular
    orphan_pages_deleted: int = 0
    pages_merged: int = 0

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

    def compile_wiki_merge(
        self,
        sources: list[SourceEntry],
        **kwargs: Any,
    ) -> dict[str, tuple[str, str]]:
        """Compile source entries with merge awareness of existing wiki.

        Loads existing wiki pages, passes them to the LLM alongside new/changed
        sources, and parses the LLM decisions (create/update/merge).

        Args:
            sources: New or changed source entries.
            **kwargs: Additional keyword arguments forwarded to
                :meth:`~ikki.wiki.compile.LLMWiki.compile_merge`.

        Returns:
            Dictionary mapping page names to ``(decision, content)`` tuples.
        """
        logger.info("Merge-compiling wiki from %d source(s)", len(sources))
        llm_wiki = LLMWiki(config=self.config)
        pages = llm_wiki.compile_merge(sources, self.output_dir, **kwargs)
        logger.info("Merge-compiled %d wiki page(s)", len(pages))
        return pages

    def _delete_orphan_pages(
        self,
        removed_sources: list[str],
    ) -> list[Path]:
        """Delete wiki pages whose source files were removed.

        Args:
            removed_sources: Filenames of removed source files.

        Returns:
            List of deleted page paths.
        """
        if not removed_sources:
            return []

        wiki_dir = self.output_dir / "wikis"
        if not wiki_dir.is_dir():
            return []

        deleted: list[Path] = []
        for page_file in wiki_dir.glob("*.md"):
            page_content = page_file.read_text(encoding="utf-8")
            for removed in removed_sources:
                if removed in page_content:
                    logger.info("Deleting orphan page: %s (source %s removed)", page_file.name, removed)
                    page_file.unlink()
                    deleted.append(page_file)
                    break  # Only delete once per page
        return deleted

    def _hash_store_path(self) -> Path:
        """Return the path for the hash store JSON file."""
        meta_dir = self.output_dir
        meta_dir.mkdir(exist_ok=True)
        return meta_dir / ".wiki-hashes.json"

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
        *,
        incremental: bool = False,
        **compile_kwargs: Any,
    ) -> IngestResult:
        """Execute the full ingest pipeline: scan → compile → write.

        Args:
            incremental: If True, detect changes and only process modified
                or new sources. Existing wiki pages are loaded as context
                for merge decisions.
            **compile_kwargs: Additional keyword arguments forwarded to
                the LLM compile step (e.g. ``max_tokens``, ``temperature``).

        Returns:
            An :class:`IngestResult` summarizing the run outcome.
        """
        if incremental:
            return self._run_incremental(**compile_kwargs)
        return self._run_full(**compile_kwargs)

    def _run_full(
        self,
        **compile_kwargs: Any,
    ) -> IngestResult:
        """Execute the full ingest pipeline (non-incremental)."""
        logger.info("Starting full ingest from %s → %s", self.source_dir, self.output_dir)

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

    def _run_incremental(
        self,
        **compile_kwargs: Any,
    ) -> IngestResult:
        """Execute the incremental ingest pipeline.

        Detects changed sources via hash diff, merges with existing pages,
        and deletes orphan pages.
        """
        logger.info("Starting incremental ingest from %s → %s", self.source_dir, self.output_dir)

        result = IngestResult(output_dir=str(self.output_dir))

        try:
            # Phase 0: Detect changes
            hash_path = self._hash_store_path()
            sources = self.scan_sources()
            result.sources = sources
            result.sources_scanned = len(sources)

            if not sources:
                logger.warning("No source files found; skipping compilation")
                return result

            diff = compute_diff(sources, hash_path)
            logger.info(
                "Diff result: %d added, %d modified, %d removed, %d unchanged",
                len(diff.added),
                len(diff.modified),
                len(diff.removed),
                len(diff.unchanged),
            )
            result.diff = diff

            if not diff.has_changes:
                logger.info("No changes detected; skipping compilation")
                return result

            # Phase 0.5: Delete orphan pages for removed sources
            deleted = self._delete_orphan_pages(diff.removed)
            result.orphan_pages_deleted = len(deleted)

            # Phase 1: Compile only changed sources
            changed_sources = [s for s in sources if s.filename in diff.changed]
            logger.info("Compiling %d changed source(s)", len(changed_sources))

            merge_pages = self.compile_wiki_merge(changed_sources, **compile_kwargs)
            result.pages_merged = len(merge_pages)

            # Phase 2: Write pages (overwrite existing, create new)
            pages_to_write = {name: content for name, (_, content) in merge_pages.items()}
            written = self.write_pages(pages_to_write, changed_sources)
            result.pages_written = len(written)

            # Map page names to output paths
            wiki_dir = Path(self.output_dir) / "wikis"
            for page_name, (decision, _) in merge_pages.items():
                slug = page_name.lower()
                slug = re.sub(r"[^a-z0-9]+", "-", slug).strip("-")
                path = wiki_dir / f"{slug}.md"
                if path.exists():
                    result.pages[page_name] = path

            # Phase 3: Update hash store
            update_hash_store(hash_path, sources, self.output_dir)
            logger.info("Hash store updated at %s", hash_path)

            logger.info(
                "Incremental ingest complete: %d changed sources → %d pages, "
                "%d orphans deleted in %s",
                len(changed_sources),
                result.pages_written,
                result.orphan_pages_deleted,
                self.output_dir,
            )

        except (FileNotFoundError, NotADirectoryError):
            raise
        except Exception as exc:
            logger.error("Ingest failed: %s", exc, exc_info=True)
            result.error = str(exc)
            raise

        return result
