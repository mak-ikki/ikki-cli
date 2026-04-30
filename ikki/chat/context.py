"""Wiki page discovery and loading for ikki context."""

from __future__ import annotations

import logging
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
