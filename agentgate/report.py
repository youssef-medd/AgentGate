"""Human-readable output for results. Console now; markdown/json for PR comments in Phase 6."""

from __future__ import annotations

from rich.console import Console
from rich.markup import escape
from rich.table import Table

from agentgate.results import CaseResult, RunResults


def fmt_pct(rate: float | None) -> str:
    return "n/a" if rate is None else f"{rate * 100:.0f}%"


def fmt_ms(ms: float | None) -> str:
    if ms is None:
        return "n/a"
    return f"{ms:.0f} ms" if ms < 1000 else f"{ms / 1000:.1f} s"


def fmt_usd(usd: float | None) -> str:
    return "n/a" if usd is None else f"${usd:.4f}"


def case_status(case: CaseResult) -> str:
    if case.runs_completed == 0:
        return "[dim]NOT RUN[/dim]"
    label = "[green]PASS[/green]" if case.passed else "[red]FAIL[/red]"
    return f"{label} [yellow](flaky)[/yellow]" if case.flaky else label


def print_run_summary(results: RunResults, console: Console) -> None:
    s = results.summary
    console.print(
        f"\n[bold]AgentGate run: {results.agent}[/bold]  "
        f"({s.cases_total} cases x {results.runs_per_case} runs, "
        f"agent version {results.agent_version}, {results.duration_s:.1f}s)"
    )

    table = Table(show_lines=False)
    table.add_column("Case")
    table.add_column("Runs", justify="right")
    table.add_column("Status")
    table.add_column("Top failure", overflow="fold")
    for case in results.cases:
        table.add_row(
            case.id,
            f"{case.runs_passed}/{case.runs_completed}",
            case_status(case),
            escape(case.failure_reasons[0]) if case.failure_reasons else "",
        )
    console.print(table)

    low, high = s.pass_rate_ci95
    console.print(
        f"Suite pass rate: [bold]{fmt_pct(s.pass_rate)}[/bold] "
        f"({s.cases_passed}/{s.cases_evaluated} cases), 95% CI {fmt_pct(low)}-{fmt_pct(high)}"
    )
    console.print(
        f"Latency p50 {fmt_ms(s.latency_p50_ms)}, p95 {fmt_ms(s.latency_p95_ms)} | "
        f"tokens/case {s.mean_tokens_per_case or 0:.0f} | "
        f"cost/case {fmt_usd(s.mean_cost_per_case_usd)} | "
        f"list-price total {fmt_usd(s.total_cost_usd)} + judge {fmt_usd(s.judge_cost_usd)}"
    )
    console.print(
        f"Requests: {s.agent_requests} to the agent + {s.judge_calls} judge calls "
        f"({s.judge_cache_hits} judge cache hits, free)"
    )
    if s.flaky_cases:
        console.print(f"Flaky: {', '.join(s.flaky_cases)}")
    if s.runs_errored:
        console.print(
            f"[red]{s.runs_errored} runs errored[/red] (agent unreachable or check error)"
        )
    for warning in results.warnings:
        console.print(f"[yellow][WARN][/yellow] {escape(warning)}")
    if results.aborted:
        console.print(f"[red][ABORTED][/red] {results.abort_reason}")
    verdict = "[green]MET[/green]" if s.meets_min_pass_rate else "[red]NOT MET[/red]"
    console.print(f"Min pass rate {fmt_pct(s.min_pass_rate)}: {verdict}")
