"""Eval config (``config.yaml``) models and loading.

The config is the app-specific half of AgentGate: where the agent lives, which
golden set to use, how many times to ask each question, and the gates. The
platform code is the same for every agent; only this file (and the dataset)
changes.

Values may reference environment variables as ``${VAR}`` or ``${VAR:-default}``,
so CI can point the same config at a local container, a canary or production.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationError, field_validator

_ENV_PATTERN = re.compile(r"\$\{(?P<name>[A-Za-z_][A-Za-z0-9_]*)(?::-(?P<default>[^}]*))?\}")


class ConfigError(Exception):
    """The config file is missing, not YAML, or does not match the schema."""


class _Strict(BaseModel):
    # Unknown keys are errors: a typo like "runs_per_cases" must not silently use the default.
    model_config = ConfigDict(extra="forbid")


class JudgeConfig(_Strict):
    model: str = Field(min_length=1)
    prompt_version: str = "v1"
    # Pinned to 0 by default so the judge is as repeatable as the provider allows.
    temperature: float = Field(default=0.0, ge=0, le=2)
    # Free tiers limit requests per minute *per model*; the judge uses its own model,
    # so it gets its own pace. None = no limit (e.g. local Ollama).
    rate_limit_rpm: float | None = Field(default=25, gt=0)
    # For reasoning models (gpt-oss: "low"; qwen3 on Groq: "none"). None = provider default.
    reasoning_effort: str | None = None


class Thresholds(_Strict):
    min_pass_rate: float = Field(default=0.85, ge=0, le=1)


class RegressionLimits(_Strict):
    max_pass_rate_drop: float = Field(default=0.05, ge=0, le=1)  # absolute (0.05 = 5 points)
    max_latency_p95_increase: float = Field(default=0.20, ge=0)  # relative (0.20 = +20%)
    max_cost_increase: float = Field(default=0.30, ge=0)  # relative
    max_tokens_increase: float = Field(default=0.30, ge=0)  # relative


class EvalConfig(_Strict):
    agent: str = Field(min_length=1)
    endpoint: str
    health: str | None = None
    dataset: str
    runs_per_case: int = Field(default=3, ge=1, le=50)
    # A case passes if passed_runs >= ceil(threshold x runs): 0.66 -> 2 of 3, or 2 of 2.
    case_pass_threshold: float = Field(default=0.66, gt=0, le=1)
    concurrency: int = Field(default=4, ge=1, le=64)
    timeout_s: float = Field(default=60, gt=0)
    # Hard budget per run: /chat calls + real judge calls. Keeps a run inside free-tier
    # daily limits (e.g. 1,000 requests/day/model) even if the golden set grows.
    max_requests: int = Field(default=300, ge=1)
    # Max /chat requests started per minute. None = no limit (local Ollama, mock agent).
    # Note: one /chat may trigger several LLM calls inside the agent (classify, answer, ...).
    rate_limit_rpm: float | None = Field(default=25, gt=0)
    judge: JudgeConfig | None = None
    thresholds: Thresholds = Field(default_factory=Thresholds)
    regression: RegressionLimits = Field(default_factory=RegressionLimits)
    # Role -> real model name, e.g. {"small": "groq/openai/gpt-oss-20b"}. Lets golden sets say
    # `model_used: small` so swapping providers does not break the dataset.
    models: dict[str, str] = Field(default_factory=dict)
    # Extra HTTP headers sent to the agent (e.g. X-AgentGate-Target: canary).
    headers: dict[str, str] = Field(default_factory=dict)

    # Set by parse_config: the folder the config file lives in (for resolving paths).
    _base_dir: Path = PrivateAttr(default=Path("."))

    @property
    def base_dir(self) -> Path:
        return self._base_dir

    @field_validator("endpoint", "health")
    @classmethod
    def _must_be_http(cls, v: str | None) -> str | None:
        if v is not None and not v.startswith(("http://", "https://")):
            raise ValueError(f"must be an http(s) URL, got {v!r}")
        return v

    @property
    def health_url(self) -> str:
        """Explicit health URL, or the endpoint with its last path segment replaced by /health."""
        if self.health:
            return self.health
        return derive_health_url(self.endpoint)

    def dataset_path(self) -> Path:
        """Resolve ``dataset`` relative to the config folder or the agent folder above it.

        The brief's layout has ``agents/x/evals/config.yaml`` with ``dataset: evals/golden.json``
        (relative to ``agents/x``), but ``dataset: golden.json`` next to the config also works.
        """
        raw = Path(self.dataset)
        if raw.is_absolute():
            return raw
        candidates = [self.base_dir / raw, self.base_dir.parent / raw]
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        return candidates[0]

    def with_overrides(self, **overrides: Any) -> EvalConfig:
        """Copy with some fields replaced (CLI flags), re-validated, keeping base_dir."""
        try:
            updated = EvalConfig.model_validate({**self.model_dump(), **overrides})
        except ValidationError as err:
            raise ConfigError(f"Invalid override: {err}") from err
        updated._base_dir = self._base_dir
        return updated

    def resolve_model(self, name: str) -> str:
        """Map a role (``small``) to its model name; literal model names pass through."""
        return self.models.get(name, name)


def derive_health_url(endpoint: str) -> str:
    base = endpoint.rstrip("/")
    if base.endswith("/chat"):
        base = base[: -len("/chat")]
    return f"{base}/health"


def expand_env(value: Any) -> Any:
    """Recursively replace ``${VAR}`` / ``${VAR:-default}`` in strings."""
    if isinstance(value, str):

        def repl(m: re.Match[str]) -> str:
            name, default = m.group("name"), m.group("default")
            if name in os.environ:
                return os.environ[name]
            if default is not None:
                return default
            raise ConfigError(f"environment variable ${{{name}}} is not set and has no default")

        return _ENV_PATTERN.sub(repl, value)
    if isinstance(value, dict):
        return {k: expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_env(v) for v in value]
    return value


def parse_config(data: Any, base_dir: Path = Path("."), source: str = "<data>") -> EvalConfig:
    if not isinstance(data, dict):
        raise ConfigError(f"Config {source} must be a YAML mapping, got {type(data).__name__}")
    data = expand_env(data)
    try:
        config = EvalConfig.model_validate(data)
    except ValidationError as err:
        lines = []
        for e in err.errors():
            loc = ".".join(str(p) for p in e["loc"]) or "<root>"
            msg = e["msg"].removeprefix("Value error, ")
            if e["type"] == "extra_forbidden":
                msg = "unknown key (typo?)"
            lines.append(f"  - {loc}: {msg}")
        raise ConfigError(f"Invalid config {source}:\n" + "\n".join(lines)) from err
    config._base_dir = base_dir
    return config


def load_config(path: str | Path) -> EvalConfig:
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise ConfigError(f"Config {path} is not valid YAML: {e}") from e
    return parse_config(data, base_dir=path.parent.resolve(), source=str(path))
