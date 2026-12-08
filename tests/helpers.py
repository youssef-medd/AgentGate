"""Small builders shared by scorer tests."""

from __future__ import annotations

import asyncio
from typing import Any

from agentgate.checks.registry import CheckResult, ScoringContext, score_check
from agentgate.config import parse_config
from agentgate.contract import ChatResponse, parse_chat_response
from agentgate.dataset import Case, CheckSpec

CONFIG = parse_config(
    {
        "agent": "t",
        "endpoint": "http://t/chat",
        "dataset": "golden.json",
        "models": {"small": "gpt-4o-mini", "large": "gpt-4o"},
        "rate_limit_rpm": None,  # unit tests never wait for rate-limit slots
    }
)


def response(answer: str = "Yes, OTP is required.", **meta: Any) -> ChatResponse:
    metadata = {
        "contract_version": "1",
        "model": "gpt-4o-mini",
        "tokens": {"input": 100, "output": 20},
        "latency_ms": 10,
        "steps": ["classify", "retrieve", "answer", "validate"],
        "retrieved_docs": ["faq/transfers.md"],
        "retrieved_context": "Transfers above 50,000 need OTP.",
        "cost_usd": 0.0001,
    }
    metadata.update(meta)
    metadata = {k: v for k, v in metadata.items() if v is not None}
    return parse_chat_response({"answer": answer, "metadata": metadata})


def ctx(
    latency_ms: float | None = 100, cost: float | None = 0.0001, judge: Any = None
) -> ScoringContext:
    case = Case.model_validate(
        {"id": "c", "input": "q?", "checks": [{"type": "steps_include", "value": "x"}]}
    )
    return ScoringContext(
        config=CONFIG, case=case, client_latency_ms=latency_ms, cost_usd=cost, judge=judge
    )


def score(
    check: dict, resp: ChatResponse | None = None, context: ScoringContext | None = None
) -> CheckResult:
    return asyncio.run(
        score_check(resp or response(), CheckSpec.model_validate(check), context or ctx())
    )
