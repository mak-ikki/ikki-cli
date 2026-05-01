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


def _strip_frontmatter(text: str) -> dict:
    """Parse YAML frontmatter and return title and body.

    If the text contains YAML frontmatter (delimited by ``---``), extract
    the title and return the body without frontmatter. Otherwise return
    the full text as the body with an empty title.

    Args:
        text: Raw markdown text, possibly with frontmatter.

    Returns:
        A dict with ``{"title": str, "body": str}``.
    """
    frontmatter_pattern = re.compile(
        r"^---\s*\n((?:.*?\n)+?)---\s*\n(.*)$",
        re.DOTALL,
    )

    match = frontmatter_pattern.match(text)
    if match:
        meta_raw = match.group(1)
        body = match.group(2)
        title = ""
        for line in meta_raw.splitlines():
            line = line.strip()
            if line.startswith("title:"):
                title = line[6:].strip().strip('"').strip("'")
                break
        return {"title": title, "body": body}

    return {"title": "", "body": text}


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
            parsed = _strip_frontmatter(page["body"])
            title = parsed["title"] or page["title"]
            body = parsed["body"]
            if body:
                pages.append(f"## Wiki Page: {title}\n\n{body}")

    if not pages:
        return ""

    return "\n\n---\n\n".join(pages)


def inject_wiki_context(
    messages: list[dict[str, str]],
    wiki_dir: Path | None = None,
) -> list[dict[str, str]]:
    """Inject wiki context into a conversation's message history.

    Loads all wiki pages and appends them as a system message after any
    existing agent system prompt.

    Args:
        messages: List of message dicts with 'role' and 'content' keys.
        wiki_dir: Path to the wiki directory. Defaults to WIKI_DIR.

    Returns:
        The messages list with wiki context injected.
    """
    context = load_wiki_context(wiki_dir)
    if not context:
        return messages

    # Insert wiki context after the first system message (agent prompt)
    wiki_message = {
        "role": "system",
        "content": f"# Knowledge Base\n\n{context}",
    }

    if messages and messages[0].get("role") == "system":
        messages.insert(1, wiki_message)
    else:
        messages.insert(0, wiki_message)

    return messages
