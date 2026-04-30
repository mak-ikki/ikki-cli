"""Tests for the LLM wiki compilation engine (ikki/wiki/compile.py)."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from ikki.config import Config
from ikki.llm.client import vLLMClient
from ikki.wiki.compile import LLMWiki, _build_user_prompt, _parse_llm_response
from ikki.wiki.scanner import SourceEntry


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def config() -> Config:
    """Minimal config for a fake vLLM endpoint."""
    return Config(
        model_url="http://localhost:9000/v1",
        model_name="test-model",
        api_key=None,
    )


@pytest.fixture
def sample_sources() -> list[SourceEntry]:
    """Create sample source entries for testing."""
    return [
        SourceEntry(
            path=Path("/tmp/src/arch.md"),
            content="# Architecture\n\nSystem uses microservices.",
            filename="arch.md",
        ),
        SourceEntry(
            path=Path("/tmp/src/usage.md"),
            content="# Usage\n\nRun with --verbose.",
            filename="usage.md",
        ),
    ]


# ---------------------------------------------------------------------------
# _build_user_prompt tests
# ---------------------------------------------------------------------------

class TestBuildUserPrompt:
    def test_includes_all_sources(self, sample_sources: list[SourceEntry]) -> None:
        """Prompt contains content from every source."""
        prompt = _build_user_prompt(sample_sources)
        assert "arch.md" in prompt
        assert "usage.md" in prompt
        assert "Architecture" in prompt
        assert "Usage" in prompt

    def test_includes_source_index(self, sample_sources: list[SourceEntry]) -> None:
        """Each source is labelled with its 1-based index."""
        prompt = _build_user_prompt(sample_sources)
        assert "SOURCE 1: arch.md" in prompt
        assert "SOURCE 2: usage.md" in prompt

    def test_includes_source_names(self, sample_sources: list[SourceEntry]) -> None:
        """Prompt includes each source's wiki-friendly name."""
        prompt = _build_user_prompt(sample_sources)
        assert "name: arch" in prompt
        assert "name: usage" in prompt

    def test_includes_end_delimiter(self, sample_sources: list[SourceEntry]) -> None:
        """Prompt ends with END OF SOURCES marker."""
        prompt = _build_user_prompt(sample_sources)
        assert "END OF SOURCES" in prompt

    def test_empty_sources_returns_header_only(self) -> None:
        """Empty source list still produces a valid prompt."""
        prompt = _build_user_prompt([])
        assert "Here are the source markdown files" in prompt
        assert "END OF SOURCES" in prompt


# ---------------------------------------------------------------------------
# _parse_llm_response tests
# ---------------------------------------------------------------------------

class TestParseLlmResponse:
    def test_parses_single_page(self) -> None:
        """Single well-formed wiki page is parsed correctly."""
        response = (
            "---\n"
            "title: Getting Started\n"
            "sources:\n"
            "  - intro.md\n"
            "---\n"
            "\n"
            "# Getting Started\n"
            "\n"
            "Welcome to the wiki."
        )
        pages = _parse_llm_response(response)
        assert len(pages) == 1
        assert "getting-started" in pages
        assert "Getting Started" in pages["getting-started"]

    def test_parses_multiple_pages(self) -> None:
        """Multiple pages separated by --- delimiters are parsed."""
        response = (
            "---\ntitle: Home\nsources:\n  - intro.md\n---\n\n# Home\n\nHi.\n\n"
            "---\ntitle: Architecture\nsources:\n  - arch.md\n---\n\n# Architecture\n\nMicroservices."
        )
        pages = _parse_llm_response(response)
        assert len(pages) == 2
        assert "home" in pages
        assert "architecture" in pages

    def test_parses_wikilinks(self) -> None:
        """Response containing wikilinks is preserved."""
        response = (
            "---\ntitle: API\nsources:\n  - api.md\n---\n\n# API\n\nSee [[Authentication]]."
        )
        pages = _parse_llm_response(response)
        assert "[[Authentication]]" in pages["api"]

    def test_empty_response_returns_empty_dict(self) -> None:
        """Empty or whitespace-only response returns {}."""
        assert _parse_llm_response("") == {}
        assert _parse_llm_response("   \n  ") == {}

    def test_no_frontmatter_returns_single_index_page(self) -> None:
        """Response without frontmatter falls back to single 'index' page."""
        response = "Some wiki content without frontmatter."
        pages = _parse_llm_response(response)
        assert len(pages) == 1
        assert "index" in pages
        assert pages["index"] == response.strip()

    def test_fallback_on_empty_after_parse(self) -> None:
        """If parsing finds no pages, whole response becomes 'index'."""
        response = "---\nno-title-field\n---\n\nBody content."
        pages = _parse_llm_response(response)
        assert len(pages) == 1
        assert "index" in pages

    def test_deduplicates_page_names(self) -> None:
        """Two pages with the same title get deduplicated names."""
        response = (
            "---\ntitle: Home\nsources:\n  - a.md\n---\n\n# Home\n\nPage A.\n\n"
            "---\ntitle: Home\nsources:\n  - b.md\n---\n\n# Home\n\nPage B."
        )
        pages = _parse_llm_response(response)
        # First gets 'home', second gets 'home-1'
        assert "home" in pages
        assert "home-1" in pages
        assert len(pages) == 2

    def test_title_is_case_insensitive(self) -> None:
        """Title extraction handles various casing."""
        response = "---\ntitle: My Wiki Page\nsources:\n  - test.md\n---\n\n# My Wiki Page"
        pages = _parse_llm_response(response)
        assert "my-wiki-page" in pages


# ---------------------------------------------------------------------------
# LLMWiki class tests (mocked LLM)
# ---------------------------------------------------------------------------

class TestLLMWiki:
    def test_compile_calls_llm_with_messages(
        self, config: Config, sample_sources: list[SourceEntry]
    ) -> None:
        """compile() sends a system + user message to the LLM client."""
        mock_client = MagicMock(spec=vLLMClient)
        mock_client.chat.return_value = (
            "---\ntitle: Arch\nsources:\n  - arch.md\n---\n\n# Arch"
        )

        wiki = LLMWiki(config, client=mock_client)
        wiki.compile(sample_sources)

        mock_client.chat.assert_called_once()
        messages = mock_client.chat.call_args[0][0]
        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"

    def test_compile_returns_pages_dict(
        self, config: Config, sample_sources: list[SourceEntry]
    ) -> None:
        """compile() returns a dict mapping page names to content."""
        mock_client = MagicMock(spec=vLLMClient)
        mock_client.chat.return_value = (
            "---\ntitle: Home\nsources:\n  - intro.md\n---\n\n# Home\n\nHi."
        )

        wiki = LLMWiki(config, client=mock_client)
        result = wiki.compile(sample_sources)

        assert isinstance(result, dict)
        assert "home" in result

    def test_compile_with_empty_sources_returns_empty_dict(
        self, config: Config
    ) -> None:
        """Empty sources list returns empty dict without calling LLM."""
        mock_client = MagicMock(spec=vLLMClient)
        wiki = LLMWiki(config, client=mock_client)
        result = wiki.compile([])

        assert result == {}
        mock_client.chat.assert_not_called()

    def test_system_prompt_includes_wiki_format_description(
        self, config: Config, sample_sources: list[SourceEntry]
    ) -> None:
        """System prompt describes YAML frontmatter, wikilinks, and format."""
        mock_client = MagicMock(spec=vLLMClient)
        mock_client.chat.return_value = "---\ntitle: Test\nsources:\n  - t.md\n---\n\n# Test"

        wiki = LLMWiki(config, client=mock_client)
        wiki.compile(sample_sources)

        messages = mock_client.chat.call_args[0][0]
        system = messages[0]["content"]
        assert "YAML frontmatter" in system or "title:" in system
        assert "wikilinks" in system.lower() or "[[" in system

    def test_llm_error_propagates_as_connection_error(
        self, config: Config, sample_sources: list[SourceEntry]
    ) -> None:
        """ConnectionError from the client is re-raised."""
        mock_client = MagicMock(spec=vLLMClient)
        mock_client.chat.side_effect = ConnectionError("server unreachable")

        wiki = LLMWiki(config, client=mock_client)
        with pytest.raises(ConnectionError, match="server unreachable"):
            wiki.compile(sample_sources)

    def test_llm_error_propagates_as_runtime_error(
        self, config: Config, sample_sources: list[SourceEntry]
    ) -> None:
        """RuntimeError from the client (non-200) is re-raised."""
        mock_client = MagicMock(spec=vLLMClient)
        mock_client.chat.side_effect = RuntimeError("vLLM error 500")

        wiki = LLMWiki(config, client=mock_client)
        with pytest.raises(RuntimeError, match="vLLM error 500"):
            wiki.compile(sample_sources)

    def test_llm_empty_response_returns_empty_dict(
        self, config: Config, sample_sources: list[SourceEntry]
    ) -> None:
        """LLM returning empty string returns empty dict."""
        mock_client = MagicMock(spec=vLLMClient)
        mock_client.chat.return_value = ""

        wiki = LLMWiki(config, client=mock_client)
        result = wiki.compile(sample_sources)

        assert result == {}

    def test_default_client_is_created_from_config(
        self, config: Config, sample_sources: list[SourceEntry]
    ) -> None:
        """LLMWiki creates its own vLLMClient when none is provided."""
        with patch("ikki.wiki.compile.vLLMClient") as mock_client_cls:
            mock_instance = MagicMock(spec=vLLMClient)
            mock_instance.chat.return_value = "---\ntitle: Test\nsources:\n  - t.md\n---\n\n# Test"
            mock_client_cls.return_value = mock_instance

            wiki = LLMWiki(config)
            wiki.compile(sample_sources)

            mock_client_cls.assert_called_once_with(config)
            mock_instance.chat.assert_called_once()

    def test_compile_passes_temperature_and_max_tokens(
        self, config: Config, sample_sources: list[SourceEntry]
    ) -> None:
        """compile() forwards temperature and max_tokens to the client."""
        mock_client = MagicMock(spec=vLLMClient)
        mock_client.chat.return_value = "---\ntitle: T\nsources:\n  - t.md\n---\n\n# T"

        wiki = LLMWiki(config, client=mock_client)
        wiki.compile(sample_sources, max_tokens=2048, temperature=0.7)

        call_kwargs = mock_client.chat.call_args[1]
        assert call_kwargs["max_tokens"] == 2048
        assert call_kwargs["temperature"] == 0.7

    def test_user_prompt_contains_source_contents(
        self, config: Config, sample_sources: list[SourceEntry]
    ) -> None:
        """User prompt includes actual content from source entries."""
        mock_client = MagicMock(spec=vLLMClient)
        mock_client.chat.return_value = "---\ntitle: Test\nsources:\n  - t.md\n---\n\n# Test"

        wiki = LLMWiki(config, client=mock_client)
        wiki.compile(sample_sources)

        messages = mock_client.chat.call_args[0][0]
        user_content = messages[1]["content"]
        assert "Architecture" in user_content
        assert "microservices" in user_content
        assert "Run with --verbose" in user_content


# ---------------------------------------------------------------------------
# Integration test (skip when vLLM is not available)
# ---------------------------------------------------------------------------

@pytest.mark.integration
def test_compile_integration(config: Config, sample_sources: list[SourceEntry]) -> None:
    """Integration test: compile with real vLLM endpoint if reachable."""
    import socket

    parsed = config.model_url
    if not parsed.startswith("http://"):
        pytest.skip("Unexpected model_url format")

    host = parsed.replace("http://", "").split("/")[0].split(":")[0]
    port_str = parsed.replace("http://", "").split("/")[0].split(":")
    port = int(port_str[1]) if len(port_str) > 1 else 8000

    try:
        sock = socket.create_connection((host, port), timeout=2)
        sock.close()
    except OSError:
        pytest.skip(f"vLLM not reachable at {config.model_url}")

    wiki = LLMWiki(config)
    result = wiki.compile(sample_sources)
    assert isinstance(result, dict)
    # Should produce at least some pages
    assert len(result) >= 1
    # Each page should be non-empty markdown
    for name, content in result.items():
        assert isinstance(name, str)
        assert isinstance(content, str)
        assert len(content) > 0
