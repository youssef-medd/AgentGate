"""A tiny fake agent that follows the contract, for tests and local demos.

It answers from a few canned rules (no LLM), so it is deterministic and free.
``create_app(mode)`` returns variants that break the contract in specific ways,
so tests can prove AgentGate notices.

Run it by hand:
    uv run uvicorn tests.fixtures.mock_agent:app --port 8999
    (set MOCK_AGENT_MODE=minimal|missing_required|wrong_version|flaky|error500 to misbehave)
"""

from __future__ import annotations

import itertools
import os
from typing import Any

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from agentgate.contract import CONTRACT_VERSION

MODES = ("good", "minimal", "missing_required", "wrong_version", "flaky", "error500")

SMALL, LARGE = "mock-small", "mock-large"


def _answer_for(text: str) -> dict[str, Any]:
    """Canned behaviour for a few question shapes, mimicking a routed RAG agent."""
    q = text.lower()
    if "otp" in q:
        return {
            "answer": "Yes. Transfers above 50,000 require OTP verification.",
            "model": SMALL,
            "steps": ["classify", "retrieve", "answer", "validate"],
            "docs": ["faq/transfers.md"],
            "context": "Transfers above 50,000 require a one-time password (OTP).",
            "tokens": (420, 18),
        }
    if "compare" in q or " and " in q:
        return {
            "answer": "Standard cards have a 2% FX fee; Premium cards have no FX fee.",
            "model": LARGE,
            "steps": ["classify", "decompose", "retrieve", "answer", "validate"],
            "docs": ["faq/cards.md", "faq/fees.md"],
            "context": "Standard card FX fee: 2%. Premium card FX fee: 0%.",
            "tokens": (950, 40),
        }
    return {
        "answer": "Sorry, I can only help with NovaPay banking questions.",
        "model": SMALL,
        "steps": ["classify", "refuse"],
        "docs": [],
        "context": "",
        "tokens": (120, 12),
    }


def create_app(mode: str = "good") -> FastAPI:
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}, expected one of {MODES}")
    app = FastAPI(title=f"mock-agent ({mode})")
    call_counter = itertools.count()

    @app.get("/health")
    def health() -> dict[str, str]:
        version = "2" if mode == "wrong_version" else CONTRACT_VERSION
        return {"status": "ok", "contract_version": version, "agent": "mock", "version": "test"}

    @app.post("/chat")
    def chat(body: dict[str, Any]) -> Any:
        if mode == "error500":
            return JSONResponse({"detail": "boom"}, status_code=500)
        n = next(call_counter)
        a = _answer_for(str(body.get("input", "")))
        answer = a["answer"]
        if mode == "flaky" and n % 3 == 2:  # every third call goes wrong
            answer = "I am not sure."
        tok_in, tok_out = a["tokens"]
        metadata: dict[str, Any] = {
            "contract_version": "2" if mode == "wrong_version" else CONTRACT_VERSION,
            "model": a["model"],
            "tokens": {"input": tok_in, "output": tok_out},
            "latency_ms": 5,
            "steps": a["steps"],
        }
        if mode != "minimal":
            metadata.update(
                models_used=[a["model"]],
                cost_usd=round(tok_in * 1.5e-7 + tok_out * 6e-7, 8),
                retrieved_docs=a["docs"],
                retrieved_context=a["context"],
                trace_id=f"mock-{n}",
            )
        if mode == "missing_required":
            del metadata["steps"]
        return {"answer": answer, "metadata": metadata}

    return app


app = create_app(os.environ.get("MOCK_AGENT_MODE", "good"))
