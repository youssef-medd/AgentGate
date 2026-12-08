"""End-to-end CLI tests against a real (local) mock agent server."""

import json
from pathlib import Path

from typer.testing import CliRunner

from agentgate.cli import app
from tests.conftest import EVALS_DIR

runner = CliRunner()


def invoke(*args: str):
    return runner.invoke(app, list(args), env={"COLUMNS": "200"})


def test_validate_contract_good_agent(mock_server) -> None:
    url = mock_server("good")
    result = invoke("validate-contract", "--endpoint", f"{url}/chat")
    assert result.exit_code == 0, result.stdout
    assert "contract v1 satisfied" in result.stdout
    assert "[WARN]" not in result.stdout


def test_validate_contract_minimal_agent_warns(mock_server) -> None:
    url = mock_server("minimal")
    result = invoke("validate-contract", "--endpoint", f"{url}/chat")
    assert result.exit_code == 0, result.stdout
    assert "optional field 'retrieved_docs' missing" in result.stdout
    assert "must_retrieve checks will be skipped" in result.stdout


def test_validate_contract_broken_agent_fails(mock_server) -> None:
    url = mock_server("missing_required")
    result = invoke("validate-contract", "--endpoint", f"{url}/chat")
    assert result.exit_code == 1
    assert "missing required field 'metadata.steps'" in result.stdout


def test_validate_contract_unreachable() -> None:
    result = invoke("validate-contract", "--endpoint", "http://127.0.0.1:9/chat", "--timeout", "2")
    assert result.exit_code == 1
    assert "[FAIL]" in result.stdout


def test_validate_dataset_with_config() -> None:
    result = invoke("validate-dataset", "--config", str(EVALS_DIR / "config.yaml"))
    assert result.exit_code == 0, result.stdout
    assert "3 cases" in result.stdout


def test_validate_dataset_reports_errors(tmp_path: Path) -> None:
    bad = tmp_path / "golden.json"
    bad.write_text(
        json.dumps(
            {"version": 1, "cases": [{"id": "x", "input": "q", "checks": [{"type": "nope"}]}]}
        )
    )
    result = invoke("validate-dataset", "--dataset", str(bad))
    assert result.exit_code == 1
    assert "unknown check type 'nope'" in result.stdout


def test_validate_dataset_judge_without_judge_config(tmp_path: Path) -> None:
    (tmp_path / "golden.json").write_text(
        json.dumps(
            {
                "version": 1,
                "cases": [
                    {"id": "x", "input": "q", "checks": [{"type": "faithfulness", "min": 0.8}]}
                ],
            }
        )
    )
    (tmp_path / "config.yaml").write_text(
        "agent: a\nendpoint: http://h/chat\ndataset: golden.json\n"
    )
    result = invoke("validate-dataset", "--config", str(tmp_path / "config.yaml"))
    assert result.exit_code == 1
    assert "no 'judge:' block" in result.stdout


def test_validate_dataset_needs_an_argument() -> None:
    assert invoke("validate-dataset").exit_code == 2
