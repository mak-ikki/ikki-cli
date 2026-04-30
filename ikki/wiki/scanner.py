"""Source markdown file scanner for the ikki wiki pipeline."""

from __future__ import annotations

import fnmatch
import logging
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

# Directories and patterns to skip during recursive scanning
EXCLUDE_PATTERNS: tuple[str, ...] = (
    "__pycache__",
    ".git",
    ".hg",
    ".svn",
    ".tox",
    ".venv",
    "venv",
    ".virtualenv",
    "node_modules",
)
EXCLUDE_GLOBS: tuple[str, ...] = (
    ".??*",  # hidden files/dirs (e.g. .env, .gitignore)
    "*.pyc",
    "*.pyo",
)


@dataclass
class SourceEntry:
    """A single source markdown file with its resolved path and content.

    Attributes:
        path: Absolute ``Path`` to the source file.
        content: Raw text read from the file.
        filename: Basename of the file (e.g. ``"architecture.md"``).
    """

    path: Path
    content: str
    filename: str

    @property
    def name(self) -> str:
        """Derive a wiki-friendly name from the filename (strip .md)."""
        return self.filename.removesuffix(".md").removesuffix(".markdown")


def _should_exclude(path: Path, rel: Path) -> bool:
    """Return True if *path* (absolute) or *rel* (relative) should be skipped.

    Checks parent directory names against ``EXCLUDE_PATTERNS``, parent names
    against hidden-dir glob ``EXCLUDE_GLOBS``, and the filename against both
    sets.
    """
    # Check relative-path components against exclude patterns
    for part in rel.parts:
        if part in EXCLUDE_PATTERNS:
            return True
        for glob_pat in EXCLUDE_GLOBS:
            if fnmatch.fnmatch(part, glob_pat):
                return True
        # Also catch hidden dirs (names starting with . but not . itself)
        if len(part) > 1 and part.startswith("."):
            return True
    return False


def scan_directory(root: str | Path) -> list[SourceEntry]:
    """Scan *root* recursively for ``.md`` files.

    Skips directories matching known non-source patterns (``__pycache__``,
    ``.git``, hidden directories, etc.) and non-markdown files.

    Args:
        root: Path to the root directory to scan.

    Returns:
        A list of :class:`SourceEntry` objects, one per discovered ``.md``
        file, in sorted (alphabetical by :attr:`~SourceEntry.path`) order.

    Raises:
        FileNotFoundError: If *root* does not exist.
        NotADirectoryError: If *root* is not a directory.
    """
    root_path = Path(root).resolve()
    if not root_path.exists():
        raise FileNotFoundError(f"Source directory not found: {root_path}")
    if not root_path.is_dir():
        raise NotADirectoryError(f"Not a directory: {root_path}")

    entries: list[SourceEntry] = []
    for md_file in root_path.rglob("*.md"):
        rel = md_file.relative_to(root_path)
        if _should_exclude(root_path, rel):
            logger.debug("Skipping excluded path: %s", md_file)
            continue
        # Also check *.markdown extension
        try:
            content = md_file.read_text(encoding="utf-8")
        except OSError as exc:
            logger.warning("Failed to read %s: %s", md_file, exc)
            continue
        entries.append(
            SourceEntry(path=md_file, content=content, filename=md_file.name)
        )

    # Also scan .markdown files
    for md_file in root_path.rglob("*.markdown"):
        rel = md_file.relative_to(root_path)
        if _should_exclude(root_path, rel):
            logger.debug("Skipping excluded path: %s", md_file)
            continue
        try:
            content = md_file.read_text(encoding="utf-8")
        except OSError as exc:
            logger.warning("Failed to read %s: %s", md_file, exc)
            continue
        entries.append(
            SourceEntry(path=md_file, content=content, filename=md_file.name)
        )

    entries.sort(key=lambda e: e.path)
    return entries
