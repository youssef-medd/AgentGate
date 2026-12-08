"""Trajectory checks: did the agent take the right *path*, not just give the right answer?

A correct answer that used the expensive model for an easy question, or skipped
retrieval and answered from memory, is still a regression worth blocking.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from agentgate.checks.params import ModelUsed, MustRetrieve, StepsInclude, StepsOrder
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


def normalize_doc(path: str) -> str:
    return path.replace("\\", "/").removeprefix("./").strip().lower()


def normalize_model(name: str) -> str:
    """Compare models ignoring litellm provider prefixes: 'openai/gpt-4o-mini' == 'gpt-4o-mini'."""
    return name.strip().lower().rsplit("/", 1)[-1]


@register("must_retrieve")
def must_retrieve(response: ChatResponse, check: CheckSpec, ctx: ScoringContext) -> CheckResult:
    args: MustRetrieve = check.args  # type: ignore[assignment]
    docs = response.metadata.retrieved_docs
    if docs is None:
        return skipped("agent did not send retrieved_docs")
    if normalize_doc(args.doc) in {normalize_doc(d) for d in docs}:
        return passed(f"retrieved {args.doc}")
    return failed(f"{args.doc} not retrieved (got {docs})")


@register("model_used")
def model_used(response: ChatResponse, check: CheckSpec, ctx: ScoringContext) -> CheckResult:
    args: ModelUsed = check.args  # type: ignore[assignment]
    actual = response.metadata.model
    # Roles ("small") are resolved through config.models; literal names pass through.
    allowed = {normalize_model(ctx.config.resolve_model(m)) for m in args.allowed}
    if normalize_model(actual) in allowed:
        return passed(f"model {actual}")
    roles = {normalize_model(v): k for k, v in ctx.config.models.items()}
    actual_label = roles.get(normalize_model(actual), actual)
    return failed(f"model_used: {actual_label} != {' or '.join(args.allowed)}")


@register("steps_include")
def steps_include(response: ChatResponse, check: CheckSpec, ctx: ScoringContext) -> CheckResult:
    args: StepsInclude = check.args  # type: ignore[assignment]
    if args.value in response.metadata.steps:
        return passed(f"step {args.value!r} present")
    return failed(f"step {args.value!r} missing from {response.metadata.steps}")


def is_subsequence(sequence: list[str], steps: list[str]) -> bool:
    """True if ``sequence`` appears in ``steps`` in order (gaps allowed)."""
    # One shared iterator: each search continues where the previous one stopped,
    # which is exactly "in order, gaps allowed".
    remaining = iter(steps)
    return all(any(step == wanted for step in remaining) for wanted in sequence)


@register("steps_order")
def steps_order(response: ChatResponse, check: CheckSpec, ctx: ScoringContext) -> CheckResult:
    args: StepsOrder = check.args  # type: ignore[assignment]
    if is_subsequence(args.sequence, response.metadata.steps):
        return passed(f"steps in order {args.sequence}")
    return failed(f"expected order {args.sequence} in {response.metadata.steps}")
