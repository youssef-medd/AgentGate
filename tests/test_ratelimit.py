import asyncio

import pytest

from agentgate.ratelimit import RateLimiter


class FakeTime:
    """A clock that only moves when someone sleeps, so tests are instant and exact."""

    def __init__(self) -> None:
        self.now = 100.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)


async def test_calls_are_spaced_evenly() -> None:
    t = FakeTime()
    limiter = RateLimiter(30, clock=t.clock, sleep=t.sleep)  # one call every 2 s
    waits = [await limiter.acquire() for _ in range(4)]
    assert waits == [0.0, 2.0, 4.0, 6.0]


async def test_time_passing_frees_slots() -> None:
    t = FakeTime()
    limiter = RateLimiter(60, clock=t.clock, sleep=t.sleep)  # one call per second
    await limiter.acquire()
    t.now += 5  # idle for a while: no waiting needed afterwards
    assert await limiter.acquire() == 0.0
    assert await limiter.acquire() == 1.0


async def test_concurrent_callers_get_distinct_slots() -> None:
    t = FakeTime()
    limiter = RateLimiter(120, clock=t.clock, sleep=t.sleep)  # every 0.5 s
    waits = await asyncio.gather(*(limiter.acquire() for _ in range(5)))
    assert sorted(waits) == [0.0, 0.5, 1.0, 1.5, 2.0]


async def test_none_disables_limiting() -> None:
    t = FakeTime()
    limiter = RateLimiter(None, clock=t.clock, sleep=t.sleep)
    assert [await limiter.acquire() for _ in range(50)] == [0.0] * 50
    assert t.sleeps == []


def test_rejects_bad_rpm() -> None:
    with pytest.raises(ValueError):
        RateLimiter(0)
