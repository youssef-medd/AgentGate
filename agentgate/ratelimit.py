"""Client-side rate limiting, so we stay under free-tier requests-per-minute limits.

Free LLM tiers answer "too many requests" with HTTP 429 instead of billing you.
Hitting 429 constantly wastes time (every retry waits) and can burn the daily
quota on failed attempts, so we pace ourselves *before* the provider has to.

The method is the simplest one that works: space calls evenly. With
``rpm=30`` a call may start at most every 2 seconds. Each caller reserves the
next free time slot, then sleeps until it arrives (outside the lock, so other
callers can reserve their slots meanwhile).
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable


class RateLimiter:
    def __init__(
        self,
        rpm: float | None,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ):
        """``rpm=None`` disables limiting (e.g. a local Ollama model or a mock agent)."""
        if rpm is not None and rpm <= 0:
            raise ValueError(f"rpm must be positive, got {rpm}")
        self.rpm = rpm
        self.interval = 60.0 / rpm if rpm else 0.0
        self._clock = clock
        self._sleep = sleep
        self._next_slot = 0.0
        self._lock = asyncio.Lock()

    async def acquire(self) -> float:
        """Wait for our turn. Returns how long we waited, in seconds."""
        if self.rpm is None:
            return 0.0
        async with self._lock:
            now = self._clock()
            start = max(now, self._next_slot)
            self._next_slot = start + self.interval
        delay = start - now
        if delay > 0:
            await self._sleep(delay)
        return max(delay, 0.0)
