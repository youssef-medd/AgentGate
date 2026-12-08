"""Text checks: deterministic assertions on the answer string."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from agentgate.checks.params import AnswerContains, AnswerMatches, AnswerNotContains
from agentgate.checks.registry import CheckResult, ScoringContext, failed, passed, register

if TYPE_CHECKING:
    from agentgate.contract import ChatResponse
    from agentgate.dataset import CheckSpec


def snippet(text: str, limit: int = 80) -> str:
    """Shortened answer for failure messages, so reports stay readable."""
    one_line = " ".join(text.split())
    return repr(one_line if len(one_line) <= limit else one_line[: limit - 3] + "...")


def _contains(answer: str, value: str, case_sensitive: bool) -> bool:
    if case_sensitive:
        return value in answer
    return value.casefold() in answer.casefold()


@register("answer_contains")
def answer_contains(response: ChatResponse, check: CheckSpec, ctx: ScoringContext) -> CheckResult:
    args: AnswerContains = check.args  # type: ignore[assignment]
    if _contains(response.answer, args.value, args.case_sensitive):
        return passed(f"found {args.value!r}")
    return failed(f"{args.value!r} not in answer {snippet(response.answer)}")


@register("answer_not_contains")
def answer_not_contains(
    response: ChatResponse, check: CheckSpec, ctx: ScoringContext
) -> CheckResult:
    args: AnswerNotContains = check.args  # type: ignore[assignment]
    if _contains(response.answer, args.value, args.case_sensitive):
        return failed(f"forbidden {args.value!r} found in answer {snippet(response.answer)}")
    return passed(f"{args.value!r} absent")


@register("answer_matches")
def answer_matches(response: ChatResponse, check: CheckSpec, ctx: ScoringContext) -> CheckResult:
    args: AnswerMatches = check.args  # type: ignore[assignment]
    flags = re.IGNORECASE if args.ignore_case else 0
    if re.search(args.regex, response.answer, flags):
        return passed(f"matched /{args.regex}/")
    return failed(f"/{args.regex}/ did not match {snippet(response.answer)}")
