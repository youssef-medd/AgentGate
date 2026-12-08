"""The check vocabulary: which check types a golden set may use, and their parameters.

This module only describes *what a dataset may say*. How each check is scored
lives in the scorer modules (``text.py``, ``trajectory.py``, ...), wired up by
``registry.py``. Keeping the vocabulary separate lets us validate a golden set
(``agentgate validate-dataset``) with friendly errors before any agent is called.

To add a new check type: add a params model here, add it to ``PARAMS_MODELS``,
and register a scorer for it. The runner does not change.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class CheckParams(BaseModel):
    # Unknown keys are errors: a typo like "vlaue" must not silently disable a check.
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


# ----- text checks ---------------------------------------------------------------
class AnswerContains(CheckParams):
    value: str = Field(min_length=1)
    case_sensitive: bool = False


class AnswerNotContains(CheckParams):
    value: str = Field(min_length=1)
    case_sensitive: bool = False


class AnswerMatches(CheckParams):
    regex: str = Field(min_length=1)
    ignore_case: bool = False

    @field_validator("regex")
    @classmethod
    def _must_compile(cls, v: str) -> str:
        try:
            re.compile(v)
        except re.error as e:
            raise ValueError(f"invalid regex: {e}") from e
        return v


# ----- judge checks --------------------------------------------------------------
class Faithfulness(CheckParams):
    min: float = Field(ge=0, le=1)


class LlmJudge(CheckParams):
    rubric: str = Field(min_length=1)
    min: float = Field(ge=0, le=1)


# ----- trajectory checks ---------------------------------------------------------
class MustRetrieve(CheckParams):
    doc: str = Field(min_length=1)


class ModelUsed(CheckParams):
    """Either ``equals`` or ``in``. Values may be roles (``small``/``large``) or model names."""

    equals: str | None = None
    in_: list[str] | None = Field(default=None, alias="in", min_length=1)

    @model_validator(mode="after")
    def _exactly_one(self) -> ModelUsed:
        if (self.equals is None) == (self.in_ is None):
            raise ValueError("model_used needs exactly one of 'equals' or 'in'")
        return self

    @property
    def allowed(self) -> list[str]:
        return [self.equals] if self.equals is not None else list(self.in_ or [])


class StepsInclude(CheckParams):
    value: str = Field(min_length=1)


class StepsOrder(CheckParams):
    sequence: list[str] = Field(min_length=1)


# ----- budget checks -------------------------------------------------------------
class MaxLatencyMs(CheckParams):
    value: float = Field(gt=0)


class MaxTokens(CheckParams):
    value: int = Field(gt=0)


class MaxCostUsd(CheckParams):
    value: float = Field(gt=0)


PARAMS_MODELS: dict[str, type[CheckParams]] = {
    "answer_contains": AnswerContains,
    "answer_not_contains": AnswerNotContains,
    "answer_matches": AnswerMatches,
    "faithfulness": Faithfulness,
    "llm_judge": LlmJudge,
    "must_retrieve": MustRetrieve,
    "model_used": ModelUsed,
    "steps_include": StepsInclude,
    "steps_order": StepsOrder,
    "max_latency_ms": MaxLatencyMs,
    "max_tokens": MaxTokens,
    "max_cost_usd": MaxCostUsd,
}

# Check types that call an LLM judge (they need a `judge:` block in config.yaml).
JUDGE_CHECK_TYPES = frozenset({"faithfulness", "llm_judge"})
