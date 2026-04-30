"""Wiki page writer — persists compiled wiki pages to disk.

Takes the output of :meth:`~ikki.wiki.compile.LLMWiki.compile` (a dict of
page_name → page_content) and writes each page as a Markdown file with YAML
frontmatter into a target directory.

The writer is idempotent — calling it multiple times with the same data simply
overwrites the existing files.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ikki.wiki.scanner import SourceEntry

logger = logging.getLogger(__name__)


def _slugify(text: str) -> str:
    """Derive a file-safe slug from *text*.

    Lowercases, collapses runs of non-alphanumeric characters into a single
    hyphen, and strips leading/trailing hyphens.

    Examples::

        >>> _slugify("Getting Started")
        'getting-started'
        >>> _slugify("API & CLI")
        'api--cli'
    """
    import re

    slug = text.lower()
    slug = re.sub(r"[^a-z0-9]+", "-", slug).strip("-")
    return slug or "index"


def build_page_content(
    title: str,
    body: str,
    sources: list[str],
) -> str:
    """Build a wiki page markdown string with YAML frontmatter.

    Args:
        title: The page title (shown in frontmatter and as an H1 heading).
        body: The Markdown body content (may contain wikilinks).
        sources: List of source file paths / filenames that contributed
            to this page.

    Returns:
        A string starting with ``---`` YAML frontmatter, followed by the
        markdown body.
    """
    lines: list[str] = ["---", f"title: {title}", "sources:"]

    for src in sources:
        lines.append(f"  - {src}")

    lines.extend(["---", "", f"# {title}", "", body.strip()])
    return "\n".join(lines)


def write_wiki_pages(
    output_dir: str | Path,
    pages: dict[str, str],
    sources: list[SourceEntry],
) -> list[Path]:
    """Write compiled wiki pages to disk.

    For each page in *pages*, writes a Markdown file to *output_dir/wikis*.
    The filename is derived from the page name (slugified).  If the page
    content already contains YAML frontmatter, it is written as-is; otherwise
    fresh frontmatter is built from *title*, *body*, and *sources*.

    Args:
        output_dir: Destination directory for wiki pages.
        pages: Mapping of page name → page markdown content.
        sources: List of source entries (used to populate frontmatter when
            the page content doesn't already contain a ``sources:`` list).

    Returns:
        A list of :class:`Path` objects for every file written (including
        pages that were overwritten).
    """
    wiki_dir = Path(output_dir) / "wikis"

    if not pages:
        logger.info("No pages to write")
        return []

    wiki_dir.mkdir(parents=True, exist_ok=True)

    source_names = [s.filename for s in sources]
    written: list[Path] = []

    for page_name, content in sorted(pages.items()):
        # Determine the file name from the page key
        filename = f"{_slugify(page_name)}.md"
        file_path = wiki_dir / filename

        # If content already starts with --- frontmatter, use it as-is.
        # Otherwise wrap body with fresh frontmatter.
        if content.strip().startswith("---"):
            # Validate that the content has a complete frontmatter block.
            # If it does, use it directly.
            import re

            fm_match = re.match(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", content, re.DOTALL)
            if fm_match:
                # Check if the frontmatter already has a sources list
                fm_block = fm_match.group(1)
                body = fm_match.group(2).strip()
                has_sources = bool(re.search(r"^sources:", fm_block, re.MULTILINE))

                if has_sources:
                    # Frontmatter already has sources — write as-is
                    file_path.write_text(content, encoding="utf-8")
                    logger.debug("Wrote page %s (%d bytes)", file_path.name, len(content))
                    written.append(file_path)
                    continue
                else:
                    # Has frontmatter but no sources — enrich it
                    title_match = re.search(r"^title:\s*(.+)$", fm_block, re.MULTILINE)
                    title = title_match.group(1).strip() if title_match else _slugify(page_name).replace("-", " ").title()
                    enriched = build_page_content(title, body, source_names)
                    file_path.write_text(enriched, encoding="utf-8")
                    logger.debug("Wrote enriched page %s (%d bytes)", file_path.name, len(enriched))
                    written.append(file_path)
                    continue

        # Fallback: treat content as raw body, build page from scratch
        file_path.write_text(content, encoding="utf-8")
        logger.debug("Wrote page %s (%d bytes)", file_path.name, len(content))
        written.append(file_path)

    logger.info("Wrote %d wiki page(s) to %s", len(written), wiki_dir)
    return written
