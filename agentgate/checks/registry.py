"""Check registry: maps a check ``type`` to the function that scores it.

Each scorer has the same signature::

    def score(response: ChatResponse, check: CheckSpec, ctx: ScoringContext) -> CheckResult

(it may also be ``async``, e.g. LLM judges). The runner only ever calls
:func:`score_check`, so adding a check type means adding a params model in
``params.py`` and a ``@register``-ed scorer; the runner does not change.
"""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel

from agentgate.checks.params import PARAMS_MODELS

if TYPE_CHECKING:
    from agentgate.config import EvalConfig
    from agentgate.contract import ChatResponse
    from agentgate.dataset import Case, CheckSpec

Status = Literal["pass", "fail", "skipped", "error"]

# Modules whose import registers the built-in scorers.
_BUILTIN_MODULES = ("text", "trajectory", "budget", "judge")


class CheckResult(BaseModel):
    """Outcome of one check on one response.

    ``skipped`` = the agent did not send the data this check needs (not a failure).
    ``error``   = the check itself could not run (e.g. bad judge JSON); counts as not passed.
    """

    status: Status
    score: float | None = None
    detail: str = ""
    check: str = ""  # human label, filled in by score_check
    cost_usd: float = 0.0  # cost of scoring itself (LLM judges)


def passed(detail: str = "", score: float | None = 1.0, cost_usd: float = 0.0) -> CheckResult:
    return CheckResult(status="pass", score=score, detail=detail, cost_usd=cost_usd)


def failed(detail: str, score: float | None = 0.0, cost_usd: float = 0.0) -> CheckResult:
    return CheckResult(status="fail", score=score, detail=detail, cost_usd=cost_usd)


def skipped(reason: str) -> CheckResult:
    return CheckResult(status="skipped", detail=reason)


def errored(reason: str, cost_usd: float = 0.0) -> CheckResult:
    return CheckResult(status="error", detail=reason, cost_usd=cost_usd)


@dataclass
class ScoringContext:
    """Everything a scorer may need besides the response and the check itself."""

    config: EvalConfig
    case: Case
    client_latency_ms: float | None
    cost_usd: float | None  # agent-reported, or computed from tokens; None if unknown
    judge: Any = None  # a JudgeClient when the config has a judge block


Scorer = Callable[
    ["ChatResponse", "CheckSpec", ScoringContext], CheckResult | Awaitable[CheckResult]
]

_SCORERS: dict[str, Scorer] = {}
_builtins_loaded = False


def register(check_type: str) -> Callable[[Scorer], Scorer]:
    """Decorator: register ``fn`` as the scorer for ``check_type``."""
    if check_type not in PARAMS_MODELS:
        raise ValueError(f"'{check_type}' has no params model in checks/params.py")

    def decorator(fn: Scorer) -> Scorer:
        if check_type in _SCORERS and _SCORERS[check_type] is not fn:
            raise ValueError(f"scorer for '{check_type}' registered twice")
        _SCORERS[check_type] = fn
        return fn

    return decorator


def load_builtin_checks() -> None:
    """Import the built-in scorer modules once (importing them registers the scorers)."""
    global _builtins_loaded
    if _builtins_loaded:
        return
    for name in _BUILTIN_MODULES:
        importlib.import_module(f"agentgate.checks.{name}")
    _builtins_loaded = True


def get_scorer(check_type: str) -> Scorer:
    load_builtin_checks()
    try:
        return _SCORERS[check_type]
    except KeyError:
        raise KeyError(f"no scorer registered for check type '{check_type}'") from None


def registered_types() -> set[str]:
    load_builtin_checks()
    return set(_SCORERS)


async def score_check(response: ChatResponse, check: CheckSpec, ctx: ScoringContext) -> CheckResult:
    """Run one check. A crashing scorer becomes an ``error`` result, never a pass."""
    scorer = get_scorer(check.type)
    try:
        result = scorer(response, check, ctx)
        if inspect.isawaitable(result):
            result = await result
    except Exception as e:  # a bug or outage in one check must not kill the whole run
        result = errored(f"scorer crashed: {e!r}")
    return result.model_copy(update={"check": check.describe()})
