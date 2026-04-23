"""Typer-based CLI app for ikki — version, chat, and ingest commands."""

import sys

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
        typer.echo(ctx.get_help())
        raise typer.Exit(0)
    ctx.ensure_object(dict)
    ctx.obj["verbose"] = verbose


@app.command("version")
def version_cmd() -> None:
    """Print the version and exit."""
    typer.echo(f"ikki, version {__version__}")


@app.command()
def chat(message: str = typer.Argument(..., help="Message to send to the LLM")) -> None:
    """Send a message to the configured LLM and print the response."""
    typer.echo(f"Would send: {message}")


@app.command()
def ingest(path: str = typer.Argument(..., help="Path to the file to ingest")) -> None:
    """Ingest a file for later querying."""
    typer.echo(f"Would ingest: {path}")


def run() -> None:
    """Entry-point wrapper for console_scripts."""
    try:
        app()
    except SystemExit as e:
        sys.exit(e.code if e.code is not None else 0)
    except Exception as e:
        typer.echo(f"Error: {e}", err=True)
        sys.exit(1)
