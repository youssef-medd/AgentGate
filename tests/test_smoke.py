"""Smoke test: the package imports and the CLI starts."""

from typer.testing import CliRunner

from agentgate import __version__
from agentgate.cli import app


def test_version_command_prints_version() -> None:
    result = CliRunner().invoke(app, ["version"])
    assert result.exit_code == 0
    assert __version__ in result.stdout
