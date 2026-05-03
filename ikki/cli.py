"""Typer-based CLI app for ikki — version, chat, and ingest commands."""

import sys
from pathlib import Path

import typer

from ikki import __version__

app = typer.Typer(
    name="ikki",
    help="ikki — A CLI tool for interacting with local LLMs via vLLM.",
    add_completion=False,
)


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    verbose: bool = typer.Option(False, "--verbose", "-V", help="Enable verbose output."),
    show_version: bool = typer.Option(
        False, "--version", help="Show the version and exit."
    ),
) -> None:
    """ikki — A CLI tool for interacting with local LLMs via vLLM."""
    if show_version:
        typer.echo(f"ikki, version {__version__}")
        raise typer.Exit(0)
    if ctx.invoked_subcommand is None:
        # No subcommand — launch the TUI
        try:
            from ikki.tui.app import IkkiTUI

            IkkiTUI().run()
        except KeyboardInterrupt:
            raise typer.Exit(0)
        except Exception as exc:
            typer.echo(f"Error starting TUI: {exc}", err=True)
            raise typer.Exit(1)
        return
    ctx.ensure_object(dict)
    ctx.obj["verbose"] = verbose


@app.command("version")
def version_cmd() -> None:
    """Print the version and exit."""
    typer.echo(f"ikki, version {__version__}")


@app.command()
def chat(
    message: str | None = typer.Option(
        None, "--message", "-m", help="Single message to send (interactive mode otherwise)",
    ),
    agent: str = typer.Option(
        "aniki", "--agent", "-a", help="Agent name to use for the chat",
    ),
) -> None:
    """Start an interactive chat session with the configured LLM.

    In interactive mode (default), type messages and receive responses.
    Use ``/exit`` or ``/quit`` to end the session.

    For single-shot usage, provide ``--message``.
    """
    from ikki.chat.command import create_chat_command

    typer.echo(f"Chatting with agent: {agent}")

    try:
        cmd = create_chat_command(agent_name=agent)
    except SystemExit:
        raise
    except Exception as exc:
        typer.echo(f"Error starting chat: {exc}", err=True)
        raise SystemExit(1)

    try:
        cmd.run(message=message)
    except SystemExit:
        raise
    except Exception as exc:
        typer.echo(f"Chat error: {exc}", err=True)
        raise SystemExit(1)


@app.command()
def ingest(
    path: str = typer.Argument(..., help="Path to the directory of source markdown files"),
    output: str = typer.Option("wiki", "--output", "-o", help="Output directory for wiki pages"),
    verbose: bool = typer.Option(False, "--verbose", "-V", help="Enable verbose/debug output"),
    max_tokens: int = typer.Option(4096, help="Max tokens for LLM response"),
    temperature: float = typer.Option(0.3, help="LLM sampling temperature"),
) -> None:
    """Ingest markdown source files and compile them into a structured wiki.

    Scans the given directory for .md files, sends them to the configured LLM
    for synthesis, and writes structured wiki pages to the output directory.
    """
    from ikki.config import Config
    from ikki.wiki.ingest import Ingestor

    if verbose:
        import logging

        logging.basicConfig(level=logging.DEBUG, format="%(levelname)s %(name)s: %(message)s")

    typer.echo(f"Ingesting sources from: {path}")

    config = Config.load()
    ingestor = Ingestor(
        source_dir=path,
        output_dir=output,
        config=config,
        verbose=verbose,
    )

    try:
        result = ingestor.run(max_tokens=max_tokens, temperature=temperature)
        if result.error:
            typer.echo(f"Error: {result.error}", err=True)
            raise SystemExit(1)

        typer.echo(f"Scanned {result.sources_scanned} source file(s)")
        typer.echo(f"Wrote {result.pages_written} wiki page(s) to {output}/")
        for page_name, page_path in sorted(result.pages.items()):
            typer.echo(f"  - {page_name} → {page_path}")

    except FileNotFoundError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise SystemExit(1)
    except NotADirectoryError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise SystemExit(1)


# ── Wiki subcommands ─────────────────────────────────────────────────

wiki_app = typer.Typer(
    name="wiki",
    help="Wiki management commands.",
    add_completion=False,
)
app.add_typer(wiki_app, name="wiki")


@wiki_app.command("doctor")
def wiki_doctor(
    path: str = typer.Option(
        "wiki/wikis", "--path", "-p", help="Path to the wiki/wikis directory"
    ),
) -> None:
    """Scan wiki for broken [[Wikilinks]] and orphan pages.

    Validates that every [[PageName]] reference points to an existing wiki
    page, and flags pages that are never referenced by any other page.
    """
    from ikki.wiki.doctor import run_doctor

    report = run_doctor(Path(path))
    typer.echo(report.summary())

    if report.has_issues:
        raise SystemExit(1)


def run() -> None:
    """Entry-point wrapper for console_scripts."""
    try:
        app()
    except SystemExit as e:
        sys.exit(e.code if e.code is not None else 0)
    except Exception as e:
        typer.echo(f"Error: {e}", err=True)
        sys.exit(1)
