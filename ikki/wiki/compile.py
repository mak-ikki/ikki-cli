"""LLM-powered wiki compilation engine.

Takes scanned source markdown entries and uses an LLM to synthesize
interlinked wiki pages with YAML frontmatter, wikilinks, and cross-references.

Supports two modes:
- **Standard compile** — one source → one page, no context from existing wiki
- **Merge compile** — existing wiki pages inform the LLM; it decides create,
  update, or merge per source file
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ikki.config import Config
from ikki.llm.client import vLLMClient
from ikki.wiki.scanner import SourceEntry

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are an expert technical writer building a structured wiki from raw "
    "markdown source files. Your job is to synthesize the sources into clean, "
    "well-organized wiki pages.\n\n"
    "For each source file, produce ONE wiki page following this exact format:\n\n"
    "---\n"
    "title: <A descriptive title derived from the source content>\n"
    "sources:\n"
    "  - <source filename>\n"
    "---\n\n"
    "# <Title>\n\n"
    "<Wiki content in clear markdown>\n\n"
    "Use wikilinks [[RelatedPage]] to reference other wiki pages when "
    "relevant. The wikilink name should match the target page's title.\n\n"
    "Keep content concise, well-structured with headings, and focused on "
    "actionable information.\n\n"
    "Return ONLY the wiki page(s) — one page per source file, in the same "
    "order as the sources provided below. Do NOT include any explanation or "
    "preface text outside the wiki page content."
)

MERGE_SYSTEM_PROMPT = (
    "You are an expert technical writer maintaining a living wiki. "
    "You receive new or changed source files and a list of existing wiki pages. "
    "Your job is to decide what to do with each source and produce wiki pages.\n\n"
    "For EACH source file, decide one of:\n"
    "- `create` — the source is about something new; produce a fresh wiki page\n"
    "- `update` — the source matches an existing page title; rewrite that page\n"
    "- `merge` — the source relates to an existing page; update it by adding\n"
    "  the new information while keeping what is still valid\n\n"
    "IMPORTANT: For `update` and `merge`, use the SAME title as the existing\n"
    "page so the system can replace it.\n\n"
    "Output format — one page per decision:\n\n"
    "---\n"
    "title: <Page title>\n"
    "decision: <create|update|merge>\n"
    "sources:\n"
    "  - <source filename>\n"
    "---\n\n"
    "# <Title>\n\n"
    "<Wiki content in clear markdown>\n\n"
    "Use wikilinks [[RelatedPage]] to reference other wiki pages.\n"
    "Keep content concise and well-structured.\n\n"
    "If a source is already fully covered by an existing page and adds nothing\n"
    "new, skip it entirely (produce no page for it).\n\n"
    "Return ONLY the wiki page(s). Do NOT include explanation or prefacing text."
)


class MergeDecision:
    """Decision for how to handle a wiki page relative to existing content."""

    CREATE = "create"
    UPDATE = "update"
    MERGE = "merge"
    SKIP = "skip"

    VALID = {CREATE, UPDATE, MERGE, SKIP}


# ── Standard compile ─────────────────────────────────────────────────


def _build_user_prompt(sources: list[SourceEntry]) -> str:
    """Build the user prompt that feeds source content to the LLM.

    Args:
        sources: List of scanned source entries to compile into wiki pages.

    Returns:
        A formatted string containing all source contents with clear delimiters.
    """
    parts: list[str] = []
    parts.append(
        "Here are the source markdown files to compile into wiki pages.\n"
        "Produce one wiki page per source file.\n\n"
    )
    for i, source in enumerate(sources, start=1):
        parts.append(f"--- SOURCE {i}: {source.filename} (name: {source.name}) ---")
        parts.append(source.content)
        parts.append("")

    parts.append(
        "--- END OF SOURCES ---\n\n"
        "Return the wiki pages in the same order as the sources above. "
        "Each page must start with YAML frontmatter (---) and contain "
        "markdown body with wikilinks where appropriate."
    )
    return "\n".join(parts)


def _parse_llm_response(response: str) -> dict[str, str]:
    """Parse LLM response into a dict of page_name → page_content.

    Expects each page to be a self-contained markdown document with YAML
    frontmatter bounded by ``---`` delimiters, followed by body text.

    Multi-page response example::

        ---
        title: Home
        sources:
          - intro.md
        ---

        # Home

        Welcome.

        ---
        title: API
        sources:
          - api.md
        ---

        # API

        Endpoints here.

    Args:
        response: Raw text from the LLM.

    Returns:
        Dictionary mapping page names (derived from titles) to full page content.
    """
    pages: dict[str, str] = {}

    if not response.strip():
        return pages

    # Match pages with YAML frontmatter bounded by --- delimiters.
    # Group 1 = frontmatter block, Group 2 = body text (may be empty).
    page_pattern = re.compile(
        r"---\s*\n(.*?)\n---\s*\n(.*?)(?=\n---\s*$|\Z)",
        re.DOTALL | re.MULTILINE,
    )

    for match in page_pattern.finditer(response):
        frontmatter = match.group(1)
        body = match.group(2).strip()

        # Extract title from frontmatter
        title_match = re.search(r"^title:\s*(.+)$", frontmatter, re.MULTILINE)
        if not title_match:
            logger.debug("Frontmatter without title, skipping")
            continue

        title = title_match.group(1).strip().strip('"').strip("'")
        page_name = title.lower()
        page_name = re.sub(r"[^a-z0-9]+", "-", page_name).strip("-")

        if page_name in pages:
            # Deduplicate — keep first occurrence
            page_name = f"{page_name}-{len(pages)}"

        # Full page content is frontmatter + separator + body
        full_content = f"---\n{frontmatter}\n---\n{body}" if body else f"---\n{frontmatter}\n---"
        pages[page_name] = full_content

    # Fallback: if no pages were parsed, treat the whole response as one page
    if not pages and response.strip():
        pages["index"] = response.strip()

    return pages


# ── Merge compile ─────────────────────────────────────────────────────


def _load_existing_pages(wiki_dir: str | Path) -> list[dict[str, str]]:
    """Load existing wiki page titles and frontmatter summaries.

    Reads existing wiki pages and extracts title + sources from frontmatter.
    Used to provide context to the LLM during merge mode.

    Args:
        wiki_dir: Path to the ``wiki/`` output directory.

    Returns:
        List of dicts with ``title``, ``sources`` (comma-joined), and
        ``filename`` for each existing page.
    """
    wiki_path = Path(wiki_dir) / "wikis"
    if not wiki_path.is_dir():
        return []

    pages: list[dict[str, str]] = []
    for md_file in sorted(wiki_path.glob("*.md")):
        try:
            text = md_file.read_text(encoding="utf-8")
        except OSError:
            continue

        fm_match = re.match(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", text, re.DOTALL)
        if not fm_match:
            continue

        fm_block = fm_match.group(1)
        title_match = re.search(r"^title:\s*(.+)$", fm_block, re.MULTILINE)
        title = title_match.group(1).strip() if title_match else md_file.stem

        # Extract source list
        source_lines = re.findall(r"^[\s-]+\s*(.+)$", fm_block, re.MULTILINE)
        sources = ", ".join(source_lines) if source_lines else ""

        pages.append({
            "title": title,
            "sources": sources,
            "filename": md_file.name,
        })

    return pages


def _build_merge_user_prompt(
    sources: list[SourceEntry],
    existing_pages: list[dict[str, str]],
) -> str:
    """Build the merge-mode user prompt with existing wiki context.

    Args:
        sources: New or changed source entries to compile.
        existing_pages: Existing wiki page summaries from
            :func:`_load_existing_pages`.

    Returns:
        Formatted prompt string.
    """
    parts: list[str] = []

    if existing_pages:
        parts.append(
            "## Existing Wiki Pages\n\n"
            "These pages already exist in the wiki. Use their titles for\n"
            "`update` or `merge` decisions.\n\n"
        )
        for i, page in enumerate(existing_pages, start=1):
            parts.append(f"{i}. **{page['title']}** (file: {page['filename']}")
            if page["sources"]:
                parts.append(f"   sources: {page['sources']}")
            parts.append("")
    else:
        parts.append("No existing wiki pages. All sources will be `create` decisions.\n\n")

    parts.append("## New / Changed Sources\n\n")
    for i, source in enumerate(sources, start=1):
        parts.append(f"--- SOURCE {i}: {source.filename} (name: {source.name}) ---")
        parts.append(source.content)
        parts.append("")

    parts.append(
        "--- END OF SOURCES ---\n\n"
        "For each source, decide `create`, `update`, or `merge`. "
        "Return wiki pages with YAML frontmatter including the `decision` field. "
        "Skip sources that add no new information."
    )
    return "\n".join(parts)


def _parse_merge_response(response: str) -> dict[str, tuple[str, str]]:
    """Parse LLM merge-mode response into page_name → (decision, content).

    Same format as :func:`_parse_llm_response` but extracts the ``decision``
    field from frontmatter.

    Args:
        response: Raw LLM text response.

    Returns:
        Dictionary mapping page names to ``(decision, full_page_content)`` tuples.
    """
    result: dict[str, tuple[str, str]] = {}

    if not response.strip():
        return result

    page_pattern = re.compile(
        r"---\s*\n(.*?)\n---\s*\n(.*?)(?=\n---\s*$|\Z)",
        re.DOTALL | re.MULTILINE,
    )

    for match in page_pattern.finditer(response):
        frontmatter = match.group(1)
        body = match.group(2).strip()

        title_match = re.search(r"^title:\s*(.+)$", frontmatter, re.MULTILINE)
        if not title_match:
            logger.debug("Frontmatter without title, skipping")
            continue

        title = title_match.group(1).strip().strip('"').strip("'")
        page_name = title.lower()
        page_name = re.sub(r"[^a-z0-9]+", "-", page_name).strip("-")

        if page_name in result:
            page_name = f"{page_name}-{len(result)}"

        # Extract decision from frontmatter
        decision_match = re.search(r"^decision:\s*(\S+)$", frontmatter, re.MULTILINE)
        decision = decision_match.group(1).strip().lower() if decision_match else MergeDecision.CREATE
        if decision not in MergeDecision.VALID:
            logger.debug("Unknown decision '%s', defaulting to create", decision)
            decision = MergeDecision.CREATE

        full_content = f"---\n{frontmatter}\n---\n{body}" if body else f"---\n{frontmatter}\n---"
        result[page_name] = (decision, full_content)

    return result


# ── LLMWiki class ─────────────────────────────────────────────────────


class LLMWiki:
    """Compiles source markdown files into wiki pages using an LLM.

    Args:
        config: Configuration with model URL, name, and optional API key.
        client: Optional pre-configured vLLMClient. Created from *config* if
            not provided.
    """

    def __init__(self, config: Config, client: vLLMClient | None = None) -> None:
        self._client = client or vLLMClient(config)
        self._system_prompt = SYSTEM_PROMPT

    def compile(
        self,
        sources: list[SourceEntry],
        *,
        max_tokens: int = 4096,
        temperature: float = 0.3,
    ) -> dict[str, str]:
        """Compile source entries into wiki pages via the LLM.

        Standard mode: one source → one page, no merge decisions.

        Args:
            sources: List of :class:`SourceEntry` objects to compile.
            max_tokens: Maximum tokens in the LLM response.
            temperature: Sampling temperature (lower = more deterministic).

        Returns:
            Dictionary mapping page names to full wiki page markdown content.

        Raises:
            ConnectionError: If the LLM server is unreachable.
            RuntimeError: On non-200 responses from the LLM.
        """
        if not sources:
            logger.warning("No source entries provided; returning empty wiki")
            return {}

        source_names = ", ".join(s.name for s in sources)
        logger.info(
            "Compiling wiki from %d source(s): %s", len(sources), source_names
        )

        user_prompt = _build_user_prompt(sources)

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        logger.info("Sending compile request to LLM (%d chars of user content)", len(user_prompt))

        response = self._client.chat(
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )

        if not response.strip():
            logger.warning("LLM returned empty response")
            return {}

        logger.info("LLM response: %d chars", len(response))
        pages = _parse_llm_response(response)
        logger.info("Parsed %d wiki page(s) from LLM response", len(pages))
        return pages

    def compile_merge(
        self,
        sources: list[SourceEntry],
        wiki_dir: str | Path,
        *,
        max_tokens: int = 8192,
        temperature: float = 0.3,
    ) -> dict[str, tuple[str, str]]:
        """Compile sources with merge awareness of existing wiki pages.

        Loads existing wiki page summaries, passes them to the LLM alongside
        the new/changed sources, and parses the LLM decisions (create/update/merge).

        Args:
            sources: New or changed source entries to compile.
            wiki_dir: Path to the wiki output directory (for loading existing pages).
            max_tokens: Maximum tokens in the LLM response.
            temperature: Sampling temperature.

        Returns:
            Dictionary mapping page names to ``(decision, content)`` tuples.
            Pages with ``decision=skip`` are omitted.

        Raises:
            ConnectionError: If the LLM server is unreachable.
            RuntimeError: On non-200 responses from the LLM.
        """
        if not sources:
            logger.warning("No source entries for merge; returning empty result")
            return {}

        existing = _load_existing_pages(wiki_dir)
        logger.info(
            "Merge compile: %d new/changed sources, %d existing pages",
            len(sources),
            len(existing),
        )

        user_prompt = _build_merge_user_prompt(sources, existing)

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": MERGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        logger.info("Sending merge compile request to LLM (%d chars)", len(user_prompt))

        response = self._client.chat(
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )

        if not response.strip():
            logger.warning("LLM returned empty response for merge")
            return {}

        logger.info("LLM merge response: %d chars", len(response))
        result = _parse_merge_response(response)

        # Filter out skipped pages
        filtered = {
            k: v for k, v in result.items()
            if v[0] != MergeDecision.SKIP
        }

        decisions = {k: v[0] for k, v in filtered.items()}
        logger.info(
            "Parsed %d merge page(s): %s", len(filtered), decisions
        )
        return filtered
