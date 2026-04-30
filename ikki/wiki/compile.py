"""LLM-powered wiki compilation engine.

Takes scanned source markdown entries and uses an LLM to synthesize
interlinked wiki pages with YAML frontmatter, wikilinks, and cross-references.
"""

from __future__ import annotations

import json
import logging
import re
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

        # Log source info for observability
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
