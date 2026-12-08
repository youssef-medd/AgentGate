from pathlib import Path

from typer.testing import CliRunner

from agentgate.cli import app
from agentgate.results import RunResults
from tests.conftest import EVALS_DIR

runner = CliRunner()


def test_run_writes_results(mock_server, tmp_path: Path) -> None:
    url = mock_server("good")
    out = tmp_path / "results.json"
    result = runner.invoke(
        app,
        ["run", "--config", str(EVALS_DIR / "config.yaml"), "--out", str(out), "--runs", "2"],
        env={"MOCK_AGENT_URL": url, "COLUMNS": "200"},
    )
    assert result.exit_code == 0, result.stdout
    assert "Suite pass rate: 100%" in result.stdout
    assert "Min pass rate 85%: MET" in result.stdout
    saved = RunResults.load(out)
    assert saved.runs_per_case == 2
    assert saved.summary.runs_total == 6
    assert saved.agent == "mock"


def test_run_reports_contract_violation(mock_server, tmp_path: Path) -> None:
    url = mock_server("missing_required")
    result = runner.invoke(
        app,
        ["run", "--config", str(EVALS_DIR / "config.yaml"), "--out", str(tmp_path / "r.json")],
        env={"MOCK_AGENT_URL": url, "COLUMNS": "200"},
    )
    assert result.exit_code == 2
    assert "missing required field 'metadata.steps'" in result.stdout


def test_run_unreachable_agent(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        [
            "run",
            "--config",
            str(EVALS_DIR / "config.yaml"),
            "--endpoint",
            "http://127.0.0.1:9/chat",
        ],
        env={"COLUMNS": "200"},
    )
    assert result.exit_code == 2
    assert "[FAIL]" in result.stdout


def test_run_bad_override(tmp_path: Path) -> None:
    result = runner.invoke(app, ["run", "--config", str(EVALS_DIR / "config.yaml"), "--runs", "0"])
    assert result.exit_code == 2
