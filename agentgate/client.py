"""Async HTTP client that talks to an agent through the contract.

Design choices:
- **Async** so the runner can ask many questions in parallel.
- **Retries** only for failures that are probably temporary (network errors,
  timeouts, HTTP 429 and 5xx). A 4xx or a malformed body will not fix itself.
- **Backoff**: wait longer after each failed attempt (0.5 s, 1 s, 2 s...). On a
  429 "rate limited" answer, the server's ``Retry-After`` header wins: it knows
  exactly when our quota frees up, and retrying sooner only burns attempts.
- **Client-side latency** is measured around the successful attempt. It is what
  a user would feel, and it cannot be "optimised" by an agent misreporting its
  own ``latency_ms``, so it is the number used for gating.
- A malformed response raises :class:`ContractViolation`: that is a bug in the
  agent, not a bad answer, so the run must stop instead of scoring garbage.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import httpx

from agentgate.config import derive_health_url
from agentgate.contract import (
    ChatRequest,
    ChatResponse,
    ContractViolation,
    HealthResponse,
    parse_chat_response,
    parse_health_response,
)

RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})
MAX_RETRY_AFTER_S = 60.0  # never trust a server to park us for longer than this


def retry_after_seconds(resp: httpx.Response) -> float | None:
    """Seconds from a numeric ``Retry-After`` header, capped; None if absent or unparseable."""
    raw = resp.headers.get("retry-after")
    if raw is None:
        return None
    try:
        return min(max(float(raw), 0.0), MAX_RETRY_AFTER_S)
    except ValueError:
        return None  # HTTP-date form: fall back to our own backoff


class AgentUnavailable(Exception):
    """The agent could not be reached (or kept failing) after all retries."""


@dataclass
class ChatCall:
    """Outcome of one ``/chat`` call.

    ``response`` is ``None`` when the call failed (``error`` says why); such a run
    counts as an error for its case but does not stop the whole suite.
    """

    response: ChatResponse | None
    client_latency_ms: float | None
    attempts: int
    error: str | None = None


class AgentClient:
    def __init__(
        self,
        endpoint: str,
        health_url: str | None = None,
        *,
        timeout_s: float = 60.0,
        retries: int = 3,
        backoff_s: float = 0.5,
        headers: dict[str, str] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ):
        self.endpoint = endpoint
        self.health_url = health_url or derive_health_url(endpoint)
        self.retries = retries
        self.backoff_s = backoff_s
        self._sleep = sleep
        self._http = httpx.AsyncClient(
            timeout=timeout_s, headers=headers or {}, transport=transport
        )

    async def __aenter__(self) -> AgentClient:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._http.aclose()

    async def health(self) -> HealthResponse:
        try:
            resp = await self._http.get(self.health_url)
        except httpx.HTTPError as e:
            raise AgentUnavailable(f"GET {self.health_url} failed: {e!r}") from e
        if resp.status_code != 200:
            raise AgentUnavailable(f"GET {self.health_url} returned HTTP {resp.status_code}")
        return parse_health_response(_json_or_violation(resp, "GET /health response"))

    async def chat(self, text: str, session_id: str | None = None) -> ChatCall:
        body = ChatRequest(input=text, session_id=session_id).model_dump(exclude_none=True)
        last_error = "no attempt made"
        attempts = 0
        wait_s: float | None = None  # set by Retry-After, else exponential backoff
        for attempt in range(self.retries + 1):
            attempts = attempt + 1
            if attempt:
                backoff = self.backoff_s * 2 ** (attempt - 1)
                await self._sleep(wait_s if wait_s is not None else backoff)
                wait_s = None
            start = time.perf_counter()
            try:
                resp = await self._http.post(self.endpoint, json=body)
            except httpx.TimeoutException:
                last_error = "timeout"
                continue
            except httpx.TransportError as e:
                last_error = f"network error: {e!r}"
                continue
            latency_ms = (time.perf_counter() - start) * 1000

            if resp.status_code in RETRYABLE_STATUS:
                last_error = f"HTTP {resp.status_code}"
                if resp.status_code == 429:
                    last_error += " (rate limited)"
                wait_s = retry_after_seconds(resp)
                continue
            if resp.status_code != 200:
                return ChatCall(None, None, attempts, f"HTTP {resp.status_code}: {resp.text[:200]}")
            parsed = parse_chat_response(_json_or_violation(resp, "POST /chat response"))
            return ChatCall(parsed, latency_ms, attempts)
        return ChatCall(None, None, attempts, f"failed after {attempts} attempts: {last_error}")


def _json_or_violation(resp: httpx.Response, where: str) -> Any:
    try:
        return resp.json()
    except ValueError as e:
        raise ContractViolation(where, [f"body is not valid JSON: {resp.text[:200]!r}"]) from e
