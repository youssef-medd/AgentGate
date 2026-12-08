"""Statistics for eval results, implemented by hand so every number is explainable.

Why statistics at all: an LLM can answer the same question differently each
time. One run proves little; N runs give a pass *rate*. And a pass rate measured
on 30 cases is itself uncertain, so we report a confidence interval around it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

Z_95 = 1.959963984540054  # standard normal quantile for a two-sided 95% interval


def wilson_interval(successes: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """95% Wilson score confidence interval for a proportion ``successes / n``.

    Plain English: "given what we saw, the true pass rate is very likely between
    low and high". Unlike the naive ``p +/- z*sqrt(p(1-p)/n)``, Wilson stays inside
    [0, 1] and behaves well for small ``n`` and for rates near 0% or 100%
    (10/10 passing gives roughly 72%-100%, not a meaningless 100%-100%).

    With no data (``n == 0``) we know nothing, so the interval is the full [0, 1].
    """
    if n < 0 or successes < 0 or successes > n:
        raise ValueError(f"invalid counts: successes={successes}, n={n}")
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    z2 = z * z
    denom = 1 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    margin = (z / denom) * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return (max(0.0, center - margin), min(1.0, center + margin))


def percentile(values: Sequence[float], pct: float) -> float | None:
    """Percentile with linear interpolation between ranks (same as numpy's default).

    p95 latency = "95% of calls were at least this fast". It is a better gate
    than the mean because users notice the slow tail, and the mean hides it.
    """
    if not 0 <= pct <= 100:
        raise ValueError(f"percentile must be in [0, 100], got {pct}")
    if not values:
        return None
    ordered = sorted(values)
    rank = (len(ordered) - 1) * pct / 100
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return float(ordered[lower])
    weight = rank - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def pass_rate(passed: int, total: int) -> float | None:
    return passed / total if total else None


def required_passes(threshold: float, runs: int) -> int:
    """How many of ``runs`` must pass: ``ceil(threshold * runs)``.

    Gating on integer counts instead of comparing float ratios means 2/3 can never
    fail on rounding (0.667 < 0.67). The product is rounded to 9 decimals first
    because floats are inexact: 0.07 * 100 is 7.000000000000001, and a plain ceil
    would demand 8 passes instead of 7.
    """
    if runs < 0 or not 0 <= threshold <= 1:
        raise ValueError(f"invalid threshold={threshold} or runs={runs}")
    return math.ceil(round(threshold * runs, 9))


def is_flaky(rate: float | None) -> bool:
    """Flaky = sometimes passes, sometimes fails. Neither a stable pass nor a stable fail."""
    return rate is not None and 0 < rate < 1
