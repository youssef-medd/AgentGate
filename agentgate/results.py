"""The ``results.json`` schema written by ``agentgate run``.

It keeps every run of every case (for debugging) plus aggregated numbers (for
gating). Baselines (Phase 6) are built from this same file.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from agentgate.checks.registry import CheckResult

RESULTS_SCHEMA_VERSION = 1

RunStatus = Literal["pass", "fail", "error", "skipped"]


class RunResult(BaseModel):
    """One question asked once. ``skipped`` = not executed (request budget reached)."""

    run_index: int
    status: RunStatus
    answer: str | None = None
    error: str | None = None
    checks: list[CheckResult] = Field(default_factory=list)
    client_latency_ms: float | None = None
    agent_latency_ms: float | None = None
    model: str | None = None
    steps: list[str] = Field(default_factory=list)
    tokens_in: int | None = None
    tokens_out: int | None = None
    cost_usd: float | None = None
    cost_source: str = "unknown"
    judge_cost_usd: float = 0.0
    attempts: int = 0

    @property
    def completed(self) -> bool:
        return self.status != "skipped"

    @property
    def tokens_total(self) -> int | None:
        if self.tokens_in is None or self.tokens_out is None:
            return None
        return self.tokens_in + self.tokens_out


class CaseResult(BaseModel):
    id: str
    input: str
    tags: list[str] = Field(default_factory=list)
    runs: list[RunResult]
    runs_completed: int
    runs_passed: int
    pass_rate: float | None
    passed: bool
    flaky: bool
    mean_tokens: float | None = None
    mean_cost_usd: float | None = None
    failure_reasons: list[str] = Field(default_factory=list)


class SuiteSummary(BaseModel):
    cases_total: int
    cases_evaluated: int
    cases_passed: int
    pass_rate: float | None
    pass_rate_ci95: tuple[float, float]
    failed_cases: list[str]
    flaky_cases: list[str]
    runs_total: int
    runs_errored: int
    runs_skipped: int
    latency_p50_ms: float | None
    latency_p95_ms: float | None
    mean_tokens_per_case: float | None
    mean_cost_per_case_usd: float | None
    total_tokens: int
    total_cost_usd: float
    judge_cost_usd: float
    agent_requests: int = 0  # /chat attempts, retries included
    judge_calls: int = 0  # real LLM calls made by the judge
    judge_cache_hits: int = 0  # verdicts served from the disk cache (free)
    min_pass_rate: float
    meets_min_pass_rate: bool


class RunResults(BaseModel):
    schema_version: int = RESULTS_SCHEMA_VERSION
    agentgate_version: str
    agent: str
    agent_version: str | None = None  # from /health (usually the deployed git SHA)
    git_sha: str | None = None  # the repo commit the eval ran from
    endpoint: str
    dataset_path: str
    started_at: str
    finished_at: str
    duration_s: float
    runs_per_case: int
    case_pass_threshold: float
    models_seen: list[str]
    aborted: bool = False
    abort_reason: str | None = None
    warnings: list[str] = Field(default_factory=list)
    summary: SuiteSummary
    cases: list[CaseResult]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> RunResults:
        return cls.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))
