from pathlib import Path

import pytest

from agentgate.config import ConfigError, derive_health_url, load_config, parse_config
from tests.conftest import EVALS_DIR

BASE = {"agent": "a", "endpoint": "http://localhost:8001/chat", "dataset": "golden.json"}


def test_fixture_config_loads_with_defaults() -> None:
    cfg = load_config(EVALS_DIR / "config.yaml")
    assert cfg.agent == "mock"
    assert cfg.runs_per_case == 3
    assert cfg.regression.max_cost_increase == 0.30
    assert cfg.judge is None
    assert cfg.dataset_path() == EVALS_DIR / "golden.json"


def test_unknown_key_is_reported_as_typo() -> None:
    with pytest.raises(ConfigError, match=r"runs_per_cases: unknown key \(typo\?\)"):
        parse_config({**BASE, "runs_per_cases": 5})


def test_bad_values_are_reported() -> None:
    with pytest.raises(ConfigError) as exc:
        parse_config({**BASE, "endpoint": "localhost:8001", "runs_per_case": 0})
    msg = str(exc.value)
    assert "endpoint: must be an http(s) URL" in msg
    assert "runs_per_case" in msg


def test_missing_required_key() -> None:
    with pytest.raises(ConfigError, match="dataset: Field required"):
        parse_config({"agent": "a", "endpoint": "http://x/chat"})


def test_env_expansion_uses_env_then_default(monkeypatch: pytest.MonkeyPatch) -> None:
    data = {**BASE, "endpoint": "${AG_URL:-http://default:1}/chat"}
    assert parse_config(data).endpoint == "http://default:1/chat"
    monkeypatch.setenv("AG_URL", "http://canary:2")
    assert parse_config(data).endpoint == "http://canary:2/chat"


def test_env_without_default_must_be_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AG_MISSING", raising=False)
    with pytest.raises(ConfigError, match="AG_MISSING"):
        parse_config({**BASE, "endpoint": "${AG_MISSING}/chat"})


def test_health_url_derived_or_explicit() -> None:
    assert derive_health_url("http://h:1/chat") == "http://h:1/health"
    assert derive_health_url("http://h:1/") == "http://h:1/health"
    cfg = parse_config({**BASE, "health": "http://other/healthz"})
    assert cfg.health_url == "http://other/healthz"


def test_dataset_resolves_from_agent_folder(tmp_path: Path) -> None:
    """Brief layout: agents/x/evals/config.yaml with dataset: evals/golden.json."""
    evals = tmp_path / "evals"
    evals.mkdir()
    (evals / "golden.json").write_text("{}")
    (evals / "config.yaml").write_text(
        "agent: x\nendpoint: http://h/chat\ndataset: evals/golden.json\n"
    )
    cfg = load_config(evals / "config.yaml")
    assert cfg.dataset_path().resolve() == (evals / "golden.json").resolve()


def test_model_roles() -> None:
    cfg = parse_config({**BASE, "models": {"small": "gpt-4o-mini"}})
    assert cfg.resolve_model("small") == "gpt-4o-mini"
    assert cfg.resolve_model("claude-x") == "claude-x"


def test_file_errors(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("agent: [unclosed")
    with pytest.raises(ConfigError, match="not valid YAML"):
        load_config(bad)
    (tmp_path / "list.yaml").write_text("- a\n- b\n")
    with pytest.raises(ConfigError, match="must be a YAML mapping"):
        load_config(tmp_path / "list.yaml")


def test_free_tier_defaults() -> None:
    cfg = parse_config({**BASE, "judge": {"model": "groq/openai/gpt-oss-20b"}})
    assert cfg.max_requests == 300
    assert cfg.rate_limit_rpm == 25
    assert cfg.judge is not None and cfg.judge.rate_limit_rpm == 25
    assert parse_config({**BASE, "rate_limit_rpm": None}).rate_limit_rpm is None
    with pytest.raises(ConfigError, match="max_eval_cost_usd: unknown key"):
        parse_config({**BASE, "max_eval_cost_usd": 0.5})  # replaced by max_requests
