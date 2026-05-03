"""Wiki doctor — scan wiki pages for broken wikilinks and orphans.

Checks that every ``[[PageName]]`` reference points to an existing wiki page,
and flags pages that are never referenced by any other page.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

# Regex to find [[Wikilink]] references in markdown
_WIKILINK_RE = __import__("re").compile(r"\[\[([^\]]+)\]\]")


@dataclass
class BrokenLink:
    """A wikilink that points to a non-existent page."""

    page: str        # source page containing the link
    link: str        # the [[LinkName]] text
    expected: str    # the file slug that should exist


@dataclass
class WikiDoctorReport:
    """Structured report from a wiki doctor scan."""

    total_pages: int = 0
    total_links: int = 0
    broken_links: list[BrokenLink] = field(default_factory=list)
    orphan_pages: list[str] = field(default_factory=list)

    @property
    def has_issues(self) -> bool:
        """True when there are broken links or orphan pages."""
        return bool(self.broken_links or self.orphan_pages)

    def summary(self) -> str:
        """Human-readable summary of the report."""
        lines: list[str] = []
        lines.append(f"Wiki Doctor Report")
        lines.append(f"{'=' * 30}")
        lines.append(f"Pages scanned: {self.total_pages}")
        lines.append(f"Links found: {self.total_links}")
        lines.append(f"Broken links: {len(self.broken_links)}")
        lines.append(f"Orphan pages: {len(self.orphan_pages)}")
        lines.append("")

        if self.broken_links:
            lines.append("## Broken Links")
            for bl in self.broken_links:
                lines.append(
                    f"- `{bl.link}` in **{bl.page}** → expected `{bl.expected}.md`"
                )
            lines.append("")

        if self.orphan_pages:
            lines.append("## Orphan Pages (not referenced by any other page)")
            for orphan in self.orphan_pages:
                lines.append(f"- {orphan}")
            lines.append("")

        if not self.has_issues:
            lines.append("✅ Wiki is healthy — no issues found.")
            lines.append("")

        return "\n".join(lines)


def _page_title_to_slug(title: str) -> str:
    """Convert a wiki page title to the expected file slug."""
    import re
    slug = title.lower()
    slug = re.sub(r"[^a-z0-9]+", "-", slug).strip("-")
    return slug


def _load_page_titles(wiki_dir: Path) -> dict[str, str]:
    """Load page title → slug mapping from existing wiki pages.

    Returns:
        Dict mapping slug (e.g. ``testing-guide``) to display title.
    """
    pages: dict[str, str] = {}
    if not wiki_dir.is_dir():
        return pages

    import re
    for md_file in sorted(wiki_dir.glob("*.md")):
        try:
            text = md_file.read_text(encoding="utf-8")
        except OSError:
            continue

        # Extract title from frontmatter
        fm_match = re.match(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", text, re.DOTALL)
        if fm_match:
            fm_block = fm_match.group(1)
            title_match = re.search(r"^title:\s*(.+)$", fm_block, re.MULTILINE)
            if title_match:
                title = title_match.group(1).strip().strip('"').strip("'")
                slug = _page_title_to_slug(title)
                pages[slug] = title
                continue

        # Fallback: use first H1
        for line in text.splitlines():
            line = line.strip()
            if line.startswith("# "):
                title = line[2:].strip()
                slug = _page_title_to_slug(title)
                pages[slug] = title
                break
        else:
            slug = md_file.stem
            pages[slug] = slug.replace("-", " ").title()

    return pages


def _extract_links(text: str) -> list[str]:
    """Extract [[Wikilink]] names from markdown text."""
    return _WIKILINK_RE.findall(text)


def scan_wikilinks(wiki_dir: Path) -> list[BrokenLink]:
    """Scan all wiki pages for broken [[Wikilink]] references.

    Args:
        wiki_dir: Path to ``wiki/wikis/`` directory.

    Returns:
        List of :class:`BrokenLink` for links pointing to non-existent pages.
    """
    existing = _load_page_titles(wiki_dir)
    broken: list[BrokenLink] = []

    if not wiki_dir.is_dir():
        return broken

    for md_file in sorted(wiki_dir.glob("*.md")):
        try:
            text = md_file.read_text(encoding="utf-8")
        except OSError:
            continue

        links = _extract_links(text)
        for link in links:
            slug = _page_title_to_slug(link)
            if slug not in existing:
                broken.append(
                    BrokenLink(
                        page=md_file.name,
                        link=link,
                        expected=slug,
                    )
                )

    return broken


def find_orphan_pages(wiki_dir: Path) -> list[str]:
    """Find wiki pages not referenced by any other page.

    A page is orphan if no other page contains a [[Wikilink]] pointing to it.

    Args:
        wiki_dir: Path to ``wiki/wikis/`` directory.

    Returns:
        List of page slugs that are orphans.
    """
    existing = _load_page_titles(wiki_dir)
    if not existing:
        return []

    referenced: set[str] = set()
    for md_file in sorted(wiki_dir.glob("*.md")):
        try:
            text = md_file.read_text(encoding="utf-8")
        except OSError:
            continue

        links = _extract_links(text)
        for link in links:
            slug = _page_title_to_slug(link)
            referenced.add(slug)

    return sorted(slug for slug in existing if slug not in referenced)


def run_doctor(wiki_dir: Path) -> WikiDoctorReport:
    """Run a full wiki doctor scan.

    Checks for broken wikilinks and orphan pages.

    Args:
        wiki_dir: Path to ``wiki/wikis/`` directory.

    Returns:
        Structured :class:`WikiDoctorReport`.
    """
    existing = _load_page_titles(wiki_dir)

    # Count total links
    total_links = 0
    if wiki_dir.is_dir():
        for md_file in wiki_dir.glob("*.md"):
            try:
                text = md_file.read_text(encoding="utf-8")
            except OSError:
                continue
            total_links += len(_extract_links(text))

    broken = scan_wikilinks(wiki_dir)
    orphans = find_orphan_pages(wiki_dir)

    return WikiDoctorReport(
        total_pages=len(existing),
        total_links=total_links,
        broken_links=broken,
        orphan_pages=orphans,
    )
