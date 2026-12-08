"""LLM-judge checks: ``faithfulness`` (grounded in retrieved context) and ``llm_judge`` (rubric)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from agentgate.checks.params import Faithfulness, LlmJudge
from agentgate.checks.registry import (
    CheckResult,
    ScoringContext,
    errored,
    failed,
    passed,
    register,
    skipped,
)
from agentgate.judges.client import JudgeError, JudgeKind, JudgeVerdict

if TYPE_CHECKING:
    from agentgate.contract import ChatResponse
    from agentgate.dataset import CheckSpec


def _verdict_result(name: str, verdict: JudgeVerdict, minimum: float) -> CheckResult:
    cached = " [cached]" if verdict.cached else ""
    op = ">=" if verdict.score >= minimum else "<"
    detail = f"{name} {verdict.score:.2f} {op} {minimum}{cached}: {verdict.reason}"
    if verdict.score >= minimum:
        return passed(detail, score=verdict.score, cost_usd=verdict.cost_usd)
    return failed(detail, score=verdict.score, cost_usd=verdict.cost_usd)


async def _ask(ctx: ScoringContext, kind: JudgeKind, fields: dict[str, str]) -> JudgeVerdict:
    if ctx.judge is None:
        raise JudgeError("no judge configured (add a 'judge:' block to config.yaml)")
    return await ctx.judge.judge(kind, fields)


@register("faithfulness")
async def faithfulness(
    response: ChatResponse, check: CheckSpec, ctx: ScoringContext
) -> CheckResult:
    args: Faithfulness = check.args  # type: ignore[assignment]
    context = response.metadata.retrieved_context
    if context is None:
        return skipped("agent did not send retrieved_context")
    try:
        verdict = await _ask(
            ctx,
            "faithfulness",
            {"question": ctx.case.input, "context": context, "answer": response.answer},
        )
    except JudgeError as e:
        return errored(str(e), cost_usd=e.cost_usd)
    return _verdict_result("faithfulness", verdict, args.min)


@register("llm_judge")
async def llm_judge(response: ChatResponse, check: CheckSpec, ctx: ScoringContext) -> CheckResult:
    args: LlmJudge = check.args  # type: ignore[assignment]
    try:
        verdict = await _ask(
            ctx,
            "rubric",
            {"question": ctx.case.input, "rubric": args.rubric, "answer": response.answer},
        )
    except JudgeError as e:
        return errored(str(e), cost_usd=e.cost_usd)
    return _verdict_result("llm_judge", verdict, args.min)
