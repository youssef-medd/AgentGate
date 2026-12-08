"""The eval runner: ask every case N times, score each answer, aggregate.

- **N runs per case** because LLM output varies; a case passes if its pass rate
  reaches ``case_pass_threshold`` (compared as counts: passes >= ceil(threshold x runs)).
- **Concurrency** via a semaphore, so independent questions run in parallel.
- **Rate limit** (``rate_limit_rpm``): /chat calls are paced so we stay under the
  free tier's requests-per-minute limit instead of collecting 429 errors.
- **Request budget** (``max_requests``): before each run we count requests used so
  far (/chat attempts + real judge calls; cache hits are free). Once the budget is
  used up, remaining runs are skipped and the run is marked ``aborted``. Runs already
  in flight finish, so usage can exceed the budget by a few requests (at most
  ``concurrency`` runs). On free tiers requests, not dollars, are the scarce resource.
- A **contract violation** stops everything immediately: it is an agent bug, and
  scores computed from malformed data would be misleading.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from agentgate import __version__
from agentgate.checks.registry import ScoringContext, score_check
from agentgate.client import AgentClient, ChatCall
from agentgate.config import ConfigError, EvalConfig
from agentgate.contract import ContractViolation, missing_optional_fields
from agentgate.dataset import Case, Dataset
from agentgate.judges.client import JudgeClient
from agentgate.pricing import resolve_cost
from agentgate.ratelimit import RateLimiter
from agentgate.results import CaseResult, RunResult, RunResults, SuiteSummary
from agentgate.stats import (
    is_flaky,
    mean,
    pass_rate,
    percentile,
    required_passes,
    wilson_interval,
)

ProgressCallback = Callable[[Case, RunResult], None]


class Runner:
    def __init__(
        self,
        config: EvalConfig,
        dataset: Dataset,
        *,
        client: AgentClient | None = None,
        judge: JudgeClient | None = None,
        on_run_done: ProgressCallback | None = None,
    ):
        if judge is None and config.judge is not None:
            judge = JudgeClient.from_config(config.judge)
        if dataset.uses_judge() and judge is None:
            raise ConfigError(
                "the dataset uses judge checks (faithfulness/llm_judge) but no judge is configured"
            )
        self.config = config
        self.dataset = dataset
        self.client = client or AgentClient(
            config.endpoint,
            config.health_url,
            timeout_s=config.timeout_s,
            headers=config.headers,
        )
        self.judge = judge
        self.on_run_done = on_run_done
        self.rate_limiter = RateLimiter(config.rate_limit_rpm)
        self.agent_requests = 0  # /chat attempts, retries included
        self.aborted = False
        self.missing_optional: Counter[str] = Counter()

    async def run(self) -> RunResults:
        started = datetime.now(UTC)
        async with self.client:
            health = await self.client.health()
            runs = await self._run_all()
        finished = datetime.now(UTC)

        case_results = [self._aggregate_case(case, runs[case.id]) for case in self.dataset.cases]
        return RunResults(
            agentgate_version=__version__,
            agent=self.config.agent,
            agent_version=health.version,
            git_sha=current_git_sha(),
            endpoint=self.config.endpoint,
            dataset_path=str(self.config.dataset_path()),
            started_at=started.isoformat(timespec="seconds"),
            finished_at=finished.isoformat(timespec="seconds"),
            duration_s=round((finished - started).total_seconds(), 2),
            runs_per_case=self.config.runs_per_case,
            case_pass_threshold=self.config.case_pass_threshold,
            models_seen=sorted({r.model for rs in runs.values() for r in rs if r.model}),
            aborted=self.aborted,
            abort_reason=(
                f"request budget max_requests={self.config.max_requests} reached "
                f"({self.requests_used} requests used)"
                if self.aborted
                else None
            ),
            warnings=self._warnings(),
            summary=self._summarize(case_results),
            cases=case_results,
        )

    async def _run_all(self) -> dict[str, list[RunResult]]:
        semaphore = asyncio.Semaphore(self.config.concurrency)
        results: dict[str, list[RunResult]] = {c.id: [] for c in self.dataset.cases}

        async def one(case: Case, index: int) -> None:
            async with semaphore:
                result = await self._run_once(case, index)
            results[case.id].append(result)
            if self.on_run_done:
                self.on_run_done(case, result)

        try:
            async with asyncio.TaskGroup() as tg:
                for case in self.dataset.cases:
                    for index in range(self.config.runs_per_case):
                        tg.create_task(one(case, index))
        except ExceptionGroup as group:
            # Surface the first real error (e.g. ContractViolation) instead of the group.
            raise group.exceptions[0] from None

        for case_runs in results.values():
            case_runs.sort(key=lambda r: r.run_index)
        return results

    async def _run_once(self, case: Case, index: int) -> RunResult:
        if self.requests_used >= self.config.max_requests:
            self.aborted = True
            return RunResult(run_index=index, status="skipped", error="request budget reached")

        await self.rate_limiter.acquire()
        call: ChatCall = await self.client.chat(
            case.input, session_id=f"agentgate-{case.id}-{index}"
        )
        self.agent_requests += call.attempts
        if call.response is None:
            return RunResult(
                run_index=index, status="error", error=call.error, attempts=call.attempts
            )

        response = call.response
        meta = response.metadata
        for name in missing_optional_fields(response):
            self.missing_optional[name] += 1
        cost, cost_source = resolve_cost(meta)

        ctx = ScoringContext(
            config=self.config,
            case=case,
            client_latency_ms=call.client_latency_ms,
            cost_usd=cost,
            judge=self.judge,
        )
        checks = [await score_check(response, chk, ctx) for chk in case.checks]
        judge_cost = sum(c.cost_usd for c in checks)

        statuses = {c.status for c in checks}
        status = "error" if "error" in statuses else "fail" if "fail" in statuses else "pass"
        return RunResult(
            run_index=index,
            status=status,
            answer=response.answer,
            checks=checks,
            client_latency_ms=call.client_latency_ms,
            agent_latency_ms=meta.latency_ms,
            model=meta.model,
            steps=meta.steps,
            tokens_in=meta.tokens.input,
            tokens_out=meta.tokens.output,
            cost_usd=cost,
            cost_source=cost_source,
            judge_cost_usd=judge_cost,
            attempts=call.attempts,
        )

    @property
    def requests_used(self) -> int:
        """Requests that count against the free-tier quota (judge cache hits are free)."""
        return self.agent_requests + (self.judge.calls if self.judge else 0)

    def _aggregate_case(self, case: Case, runs: list[RunResult]) -> CaseResult:
        completed = [r for r in runs if r.completed]
        n_passed = sum(r.status == "pass" for r in completed)
        rate = pass_rate(n_passed, len(completed))
        # Most common reasons first, so reports show the dominant failure.
        reasons: Counter[str] = Counter()
        for r in completed:
            if r.error:
                reasons[f"agent error: {r.error}"] += 1
            for c in r.checks:
                if c.status in ("fail", "error"):
                    reasons[f"{c.check}: {c.detail}"] += 1
        tokens = [r.tokens_total for r in completed if r.tokens_total is not None]
        costs = [r.cost_usd for r in completed if r.cost_usd is not None]
        return CaseResult(
            id=case.id,
            input=case.input,
            tags=case.tags,
            runs=runs,
            runs_completed=len(completed),
            runs_passed=n_passed,
            pass_rate=rate,
            passed=bool(completed)
            and n_passed >= required_passes(self.config.case_pass_threshold, len(completed)),
            flaky=is_flaky(rate),
            mean_tokens=mean(tokens),
            mean_cost_usd=mean(costs),
            failure_reasons=[reason for reason, _ in reasons.most_common()],
        )

    def _summarize(self, cases: list[CaseResult]) -> SuiteSummary:
        evaluated = [c for c in cases if c.runs_completed > 0]
        n_passed = sum(c.passed for c in evaluated)
        rate = pass_rate(n_passed, len(evaluated))
        all_runs = [r for c in cases for r in c.runs]
        latencies = [r.client_latency_ms for r in all_runs if r.client_latency_ms is not None]
        case_tokens = [c.mean_tokens for c in evaluated if c.mean_tokens is not None]
        case_costs = [c.mean_cost_usd for c in evaluated if c.mean_cost_usd is not None]
        min_rate = self.config.thresholds.min_pass_rate
        return SuiteSummary(
            cases_total=len(cases),
            cases_evaluated=len(evaluated),
            cases_passed=n_passed,
            pass_rate=rate,
            pass_rate_ci95=wilson_interval(n_passed, len(evaluated)),
            failed_cases=[c.id for c in evaluated if not c.passed],
            flaky_cases=[c.id for c in evaluated if c.flaky],
            runs_total=len(all_runs),
            runs_errored=sum(r.status == "error" for r in all_runs),
            runs_skipped=sum(r.status == "skipped" for r in all_runs),
            latency_p50_ms=percentile(latencies, 50),
            latency_p95_ms=percentile(latencies, 95),
            mean_tokens_per_case=mean(case_tokens),
            mean_cost_per_case_usd=mean(case_costs),
            total_tokens=sum(r.tokens_total or 0 for r in all_runs),
            total_cost_usd=sum(r.cost_usd or 0.0 for r in all_runs),
            judge_cost_usd=sum(r.judge_cost_usd for r in all_runs),
            agent_requests=self.agent_requests,
            judge_calls=self.judge.calls if self.judge else 0,
            judge_cache_hits=self.judge.cache_hits if self.judge else 0,
            min_pass_rate=min_rate,
            meets_min_pass_rate=rate is not None and rate >= min_rate and not self.aborted,
        )

    def _warnings(self) -> list[str]:
        impact = {
            "retrieved_docs": "must_retrieve checks were skipped",
            "retrieved_context": "faithfulness checks were skipped",
            "cost_usd": "cost was computed from tokens with the price table",
        }
        return [
            f"agent did not send '{name}' in {count} responses: {impact[name]}"
            for name, count in sorted(self.missing_optional.items())
            if name in impact
        ]


def current_git_sha() -> str | None:
    """Commit the eval ran from: $GITHUB_SHA in CI, else `git rev-parse HEAD`, else None."""
    if sha := os.environ.get("GITHUB_SHA"):
        return sha
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5, check=True
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


async def run_suite(config: EvalConfig, dataset: Dataset, **kwargs: Any) -> RunResults:
    """Convenience wrapper: ``await run_suite(config, dataset)``."""
    return await Runner(config, dataset, **kwargs).run()


__all__ = ["ContractViolation", "Runner", "run_suite"]
