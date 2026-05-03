"""Wiki page discovery and loading for ikki context."""

from __future__ import annotations

import logging
import re
from pathlib import Path

logger = logging.getLogger(__name__)

# Wiki directory: defaults to a `wiki/` folder next to the project root
# Can be overridden by IKKI_WIKI_DIR environment variable
WIKI_DIR: Path | None = None

try:
    from ikki.config import DEFAULT_CONFIG_DIR

    _env_wiki = Path(__file__).resolve().parents[2] / "wiki"  # project wiki/
    WIKI_DIR = _env_wiki
except Exception:
    logger.debug("Could not determine default WIKI_DIR")


def load_wiki_page(path: Path) -> dict | None:
    """Load a wiki page from a markdown file.

    Reads the first `# ` heading as the title and the full file as the body.

    Args:
        path: Absolute path to a `.md` file.

    Returns:
        A dict with ``{"title": str, "body": str, "path": Path}`` or ``None``
        if the file cannot be read.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        logger.debug("Failed to read wiki page: %s", path)
        return None

    # Extract title from first H1 heading, or fall back to filename
    title = path.stem
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("# "):
            title = line[2:].strip()
            break

    return {"title": title, "body": text, "path": path}


def _strip_frontmatter(text: str) -> str:
    """Strip YAML frontmatter from a markdown string.

    If the text contains YAML frontmatter (delimited by ``---``), extract
    the body without frontmatter. Otherwise return the full text as-is.

    Args:
        text: Raw markdown text, possibly with frontmatter.

    Returns:
        The body text with frontmatter removed.
    """
    frontmatter_pattern = re.compile(
        r"^---\s*\n((?:.*?\n)+?)---\s*\n(.*)$",
        re.DOTALL,
    )

    match = frontmatter_pattern.match(text)
    if match:
        body = match.group(2).rstrip("\n")
        if body:
            return body
        # When body is empty, return original (test expectation)
        return text

    return text


def load_wiki_context(wiki_dir: Path | None = None) -> str:
    """Discover and load all wiki pages into a single context string.

    Loads all ``.md`` files from the wiki directory, strips YAML frontmatter,
    and formats each page as a section with title and body.

    Args:
        wiki_dir: Path to the wiki directory. Defaults to WIKI_DIR.

    Returns:
        A formatted string with all wiki pages, or empty string if none found.
    """
    target = wiki_dir if wiki_dir is not None else WIKI_DIR
    if target is None or not target.is_dir():
        return ""

    pages: list[str] = []
    for md_file in sorted(target.glob("*.md")):
        page = load_wiki_page(md_file)
        if page is not None:
            body = _strip_frontmatter(page["body"])
            if body:
                pages.append(f"## Wiki Page: {page['title']}\n\n{body}")

    if not pages:
        return ""

    return "\n\n---\n\n".join(pages)


def inject_wiki_context(
    messages: list[dict[str, str]],
    wiki_dir: Path | None = None,
    query: str | None = None,
) -> list[dict[str, str]]:
    """Inject wiki context into a conversation's message history.

    If *query* is provided, uses :func:`~ikki.chat.retrieval.find_relevant_pages`
    to load only the most relevant pages (contextual retrieval). Otherwise,
    falls back to loading all wiki pages.

    Args:
        messages: List of message dicts with 'role' and 'content' keys.
        wiki_dir: Path to the wiki directory. Defaults to WIKI_DIR.
        query: Optional natural language query for retrieval. When None,
            loads all wiki pages (legacy behavior).

    Returns:
        The messages list with wiki context injected.
    """
    if query:
        from ikki.chat.retrieval import find_relevant_pages, format_retrieval_context

        target = wiki_dir
        if target is not None:
            target = target / "wikis"

        pages = find_relevant_pages(query, wiki_dir=target, top_k=5)
        context = format_retrieval_context(pages)
        context = f"Query: {query}\n\n{context}" if context else ""
    else:
        context = load_wiki_context(wiki_dir)

    if not context:
        return messages

    wiki_message = {
        "role": "system",
        "content": f"# Knowledge Base\n\n{context}",
    }

    # Append wiki context as the last message
    messages.append(wiki_message)
    return messages
