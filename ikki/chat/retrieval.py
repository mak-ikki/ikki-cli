"""Contextual wiki page retrieval.

Finds relevant wiki pages for a given query using naive text matching.
No embeddings, no vector DB — just keyword scoring on titles and content.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from pathlib import Path

logger = logging.getLogger(__name__)

# Stop words to ignore during scoring
_STOP_WORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "need", "dare", "ought",
    "used", "to", "of", "in", "for", "on", "with", "at", "by", "from",
    "as", "into", "through", "during", "before", "after", "above", "below",
    "between", "out", "off", "over", "under", "again", "further", "then",
    "once", "here", "there", "when", "where", "why", "how", "all", "both",
    "each", "few", "more", "most", "other", "some", "such", "no", "nor",
    "not", "only", "own", "same", "so", "than", "too", "very", "just",
    "because", "but", "and", "or", "if", "while", "that", "this", "these",
    "those", "it", "its", "i", "me", "my", "we", "our", "you", "your",
    "he", "him", "his", "she", "her", "they", "them", "their",
})


def _tokenize(text: str) -> list[str]:
    """Extract lowercase alphanumeric tokens, filtering stop words."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in tokens if t not in _STOP_WORDS and len(t) > 1]


def _score_page(title: str, body: str, query_tokens: list[str]) -> int:
    """Score a wiki page against query tokens.

    Higher score = more relevant.
    - Title match: 10 points per token
    - Body match: 1 point per token
    """
    title_tokens = set(_tokenize(title))
    body_tokens = _tokenize(body)

    score = 0
    for token in query_tokens:
        if token in title_tokens:
            score += 10
        # Count occurrences in body (up to 5 to avoid inflation)
        body_count = body_tokens.count(token)
        score += min(body_count, 5)

    return score


def find_relevant_pages(
    query: str,
    wiki_dir: Path | None = None,
    *,
    top_k: int = 5,
) -> list[dict[str, str]]:
    """Find relevant wiki pages for a query using naive text matching.

    Tokenizes the query and scores each wiki page by keyword overlap
    with title (weighted 10x) and body content.

    Args:
        query: Natural language query string.
        wiki_dir: Path to the wiki directory (``wiki/wikis/``).
            Defaults to ``WIKI_DIR/wikis`` from :mod:`ikki.chat.context`.
        top_k: Maximum number of pages to return.

    Returns:
        List of dicts with ``title``, ``body`` (stripped of frontmatter),
        ``path``, and ``score``, sorted by relevance descending.
    """
    from ikki.chat.context import WIKI_DIR, _strip_frontmatter, load_wiki_page

    target = wiki_dir
    if target is None:
        if WIKI_DIR is not None:
            target = WIKI_DIR / "wikis"
        else:
            return []

    if not target.is_dir():
        return []

    query_tokens = _tokenize(query)
    if not query_tokens:
        return []

    pages: list[dict[str, str]] = []
    for md_file in sorted(target.glob("*.md")):
        page = load_wiki_page(md_file)
        if page is None:
            continue

        score = _score_page(page["title"], page["body"], query_tokens)
        if score == 0:
            continue

        pages.append({
            "title": page["title"],
            "body": _strip_frontmatter(page["body"]),
            "path": str(page["path"]),
            "score": str(score),
        })

    # Sort by score descending, return top_k
    pages.sort(key=lambda p: int(p["score"]), reverse=True)
    return pages[:top_k]


def format_retrieval_context(
    pages: list[dict[str, str]],
    *,
    max_chars: int = 4000,
) -> str:
    """Format retrieved pages into a compact context string.

    Truncates at *max_chars* to prevent context window overflow.

    Args:
        pages: List of page dicts from :func:`find_relevant_pages`.
        max_chars: Maximum characters in the output.

    Returns:
        Formatted markdown string with page summaries.
    """
    if not pages:
        return ""

    parts: list[str] = []
    parts.append("## Relevant Knowledge Base Pages\n")

    total = 0
    for i, page in enumerate(pages, start=1):
        entry = f"### {page['title']} (score: {page['score']})\n\n"
        body = page["body"][:800].strip()  # Cap per-page body
        entry += body + "\n"
        if len(page["body"]) > 800:
            entry += "\n*(truncated)*\n"
        entry += "---\n"

        if total + len(entry) > max_chars and i > 1:
            parts.append(f"\n*... and {len(pages) - i + 1} more page(s)*\n")
            break

        parts.append(entry)
        total += len(entry)

    result = "\n".join(parts)
    if len(result) > max_chars:
        result = result[:max_chars] + "\n\n*(context truncated)*"
    return result
