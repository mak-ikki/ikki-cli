"""Hash-based change detection for the LLM wiki pipeline.

Tracks SHA-256 hashes of source files and wiki pages to detect:
- Added sources (new files not in hash store)
- Modified sources (content changed since last ingest)
- Removed sources (files gone that had wiki pages)

The hash store is persisted as JSON in `.ikki/wiki-hashes.json` so
incremental detection survives across ingest runs.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ikki.wiki.scanner import SourceEntry

logger = logging.getLogger(__name__)


def content_hash(text: str) -> str:
    """Compute a SHA-256 hex digest of *text*.

    Args:
        text: Content to hash.

    Returns:
        64-character lowercase hex digest.
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def hash_sources(sources: list[SourceEntry]) -> dict[str, str]:
    """Hash all source entries.

    Args:
        sources: Scanned source entries.

    Returns:
        Dictionary mapping ``filename`` → SHA-256 hash.
    """
    return {entry.filename: content_hash(entry.content) for entry in sources}


def hash_existing_wiki(wiki_dir: str | Path) -> dict[str, str]:
    """Hash all existing wiki pages in *wiki_dir*.

    Args:
        wiki_dir: Path to the ``wiki/wikis/`` directory.

    Returns:
        Dictionary mapping ``filename`` → SHA-256 hash.
        Empty dict if the directory does not exist or contains no ``.md`` files.
    """
    wiki_path = Path(wiki_dir) / "wikis"
    if not wiki_path.is_dir():
        return {}

    hashes: dict[str, str] = {}
    for md_file in wiki_path.glob("*.md"):
        try:
            hashes[md_file.name] = content_hash(md_file.read_text(encoding="utf-8"))
        except OSError as exc:
            logger.warning("Failed to read wiki page %s: %s", md_file.name, exc)
    return hashes


def load_hash_store(path: str | Path) -> dict[str, Any]:
    """Load a persisted hash store from JSON.

    Args:
        path: Path to the JSON hash store file.

    Returns:
        Dictionary with ``"sources"`` and ``"pages"`` sub-dicts mapping
        filenames to hashes. Empty dicts if the file does not exist.
    """
    store_path = Path(path)
    if not store_path.is_file():
        return {"sources": {}, "pages": {}}

    try:
        raw = store_path.read_text(encoding="utf-8")
        data = json.loads(raw)
        return {
            "sources": dict(data.get("sources", {})),
            "pages": dict(data.get("pages", {})),
        }
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Failed to load hash store %s: %s", store_path, exc)
        return {"sources": {}, "pages": {}}


def save_hash_store(path: str | Path, store: dict[str, Any]) -> None:
    """Persist a hash store to JSON.

    Args:
        path: Path to the JSON file.
        store: Dictionary with ``"sources"`` and ``"pages"`` sub-dicts.
    """
    store_path = Path(path)
    store_path.parent.mkdir(parents=True, exist_ok=True)
    store_path.write_text(json.dumps(store, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    logger.debug("Saved hash store to %s (%d sources, %d pages)",
                 store_path, len(store.get("sources", {})), len(store.get("pages", {})))


@dataclass
class SourceDiff:
    """Result of comparing current sources against a stored hash snapshot.

    Attributes:
        added: Filenames of sources that are new (not in store).
        modified: Filenames of sources whose content changed.
        removed: Filenames of sources that were in the store but are gone.
        unchanged: Filenames of sources with no content change.
    """

    added: list[str] = ()
    modified: list[str] = ()
    removed: list[str] = ()
    unchanged: list[str] = ()

    @property
    def has_changes(self) -> bool:
        """True when any sources were added, modified, or removed."""
        return bool(self.added or self.modified or self.removed)

    @property
    def changed(self) -> list[str]:
        """All sources that need recompilation (added + modified)."""
        return list(self.added) + list(self.modified)


def diff_sources(
    current_hashes: dict[str, str],
    stored_hashes: dict[str, str],
) -> SourceDiff:
    """Compare current source hashes against stored hashes.

    Args:
        current_hashes: Hashes from the current scan (``filename`` → hash).
        stored_hashes: Hashes from the previous ingest run.

    Returns:
        A :class:`SourceDiff` with added, modified, removed, and unchanged lists.
    """
    current_files = set(current_hashes.keys())
    stored_files = set(stored_hashes.keys())

    added = sorted(current_files - stored_files)
    removed = sorted(stored_files - current_files)

    modified = []
    unchanged = []
    for filename in sorted(current_files & stored_files):
        if current_hashes[filename] != stored_hashes[filename]:
            modified.append(filename)
        else:
            unchanged.append(filename)

    return SourceDiff(
        added=added,
        modified=modified,
        removed=removed,
        unchanged=unchanged,
    )


def compute_diff(
    sources: list[SourceEntry],
    hash_store_path: str | Path,
) -> SourceDiff:
    """Compute the full change detection for a list of source entries.

    Loads the persisted hash store, hashes the current sources, and
    returns the diff between them.

    Args:
        sources: Current scanned source entries.
        hash_store_path: Path to the persisted hash store JSON file.

    Returns:
        A :class:`SourceDiff` describing what changed.
    """
    current_hashes = hash_sources(sources)
    store = load_hash_store(hash_store_path)
    stored_hashes = store.get("sources", {})

    return diff_sources(current_hashes, stored_hashes)


def update_hash_store(
    hash_store_path: str | Path,
    sources: list[SourceEntry],
    wiki_dir: str | Path,
) -> None:
    """Recompute and persist the full hash store after a successful ingest.

    Args:
        hash_store_path: Path to the hash store JSON file.
        sources: Current source entries to hash.
        wiki_dir: Path to the wiki output directory.
    """
    store: dict[str, Any] = {
        "sources": hash_sources(sources),
        "pages": hash_existing_wiki(wiki_dir),
    }
    save_hash_store(hash_store_path, store)
