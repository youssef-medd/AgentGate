"""Cost of an agent answer.

Prefer the agent's own ``cost_usd`` (it may know about discounts or caching).
Otherwise compute it from the *real* token counts with litellm's price table.

On free tiers the actual bill is $0, so this is the **list-price cost**: what the
run would cost on a paid plan. We still gate on it, because a change that makes
every answer 3x more expensive would be a real regression in production.

litellm is imported lazily because it is large and only needed here and in judges.
"""

from __future__ import annotations

from typing import Literal

from agentgate.contract import ChatMetadata
from agentgate.llm import import_litellm

CostSource = Literal["agent", "price_table", "unknown"]


def price_from_table(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """USD cost from litellm's price table, or None if litellm or the model is unknown."""
    try:
        litellm = import_litellm()
    except ImportError:
        return None
    try:
        in_cost, out_cost = litellm.cost_per_token(
            model=model, prompt_tokens=input_tokens, completion_tokens=output_tokens
        )
    except Exception:  # litellm raises for models it has no price for
        return None
    return float(in_cost + out_cost)


def resolve_cost(meta: ChatMetadata) -> tuple[float | None, CostSource]:
    if meta.cost_usd is not None:
        return meta.cost_usd, "agent"
    cost = price_from_table(meta.model, meta.tokens.input, meta.tokens.output)
    if cost is None:
        return None, "unknown"
    return cost, "price_table"
