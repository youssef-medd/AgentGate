"""Budget checks: latency, tokens and cost limits per answer."""

from __future__ import annotations

from typing import TYPE_CHECKING

from agentgate.checks.params import MaxCostUsd, MaxLatencyMs, MaxTokens
from agentgate.checks.registry import (
    CheckResult,
    ScoringContext,
    failed,
    passed,
    register,
    skipped,
)

if TYPE_CHECKING:
    from agentgate.contract import ChatResponse
    from agentgate.dataset import CheckSpec


@register("max_latency_ms")
def max_latency_ms(response: ChatResponse, check: CheckSpec, ctx: ScoringContext) -> CheckResult:
    args: MaxLatencyMs = check.args  # type: ignore[assignment]
    latency = ctx.client_latency_ms  # client-side: what the user feels
    if latency is None:
        return skipped("client latency not measured")
    if latency <= args.value:
        return passed(f"{latency:.0f} ms <= {args.value:.0f} ms")
    return failed(f"latency {latency:.0f} ms > {args.value:.0f} ms")


@register("max_tokens")
def max_tokens(response: ChatResponse, check: CheckSpec, ctx: ScoringContext) -> CheckResult:
    args: MaxTokens = check.args  # type: ignore[assignment]
    total = response.metadata.tokens.total
    if total <= args.value:
        return passed(f"{total} tokens <= {args.value}")
    return failed(f"tokens {total} > {args.value}")


@register("max_cost_usd")
def max_cost_usd(response: ChatResponse, check: CheckSpec, ctx: ScoringContext) -> CheckResult:
    args: MaxCostUsd = check.args  # type: ignore[assignment]
    if ctx.cost_usd is None:
        return skipped("cost unknown: agent sent no cost_usd and the model has no known price")
    if ctx.cost_usd <= args.value:
        return passed(f"${ctx.cost_usd:.6f} <= ${args.value:.6f}")
    return failed(f"cost ${ctx.cost_usd:.6f} > ${args.value:.6f}")
