"""Command-line entry point: `agentgate ...`."""

import typer

from agentgate import __version__

app = typer.Typer(help="AgentGate: eval-gated CI/CD for LLM agents.", no_args_is_help=True)


@app.callback()
def main() -> None:
    """AgentGate: eval-gated CI/CD for LLM agents."""


@app.command()
def version() -> None:
    """Print the AgentGate version."""
    typer.echo(__version__)
