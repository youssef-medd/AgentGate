"""LLM judge client: render a versioned prompt, call the judge model, parse a score, cache it.

Why each piece exists:
- **Pinned model, prompt version and temperature 0**: a judge is a measuring
  instrument. If the ruler changes between the baseline and the PR, a score
  change could be the ruler, not the agent.
- **Strict JSON parsing**: if the judge's output cannot be parsed, the check is an
  ``error``, never a ``pass``. A broken judge must not wave changes through.
- **Disk cache** keyed by everything that affects the verdict (model, prompt
  version, kind, inputs): re-running CI on the same answers costs nothing, and
  replay mode (Phase 7) can score recorded answers without any LLM.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from string import Template
from typing import Any, Literal

from agentgate.config import JudgeConfig
from agentgate.llm import import_litellm
from agentgate.ratelimit import RateLimiter

PROMPTS_DIR = Path(__file__).parent / "prompts"
DEFAULT_CACHE_DIR = Path(".agentgate/cache")

JudgeKind = Literal["faithfulness", "rubric"]
# (model, messages, temperature, **provider params) -> (response text, cost in USD)
CompletionFn = Callable[..., Awaitable[tuple[str, float]]]


class JudgeError(Exception):
    """The judge could not produce a usable verdict. ``cost_usd`` is still counted."""

    def __init__(self, message: str, cost_usd: float = 0.0):
        super().__init__(message)
        self.cost_usd = cost_usd


@dataclass(frozen=True)
class JudgeVerdict:
    score: float
    reason: str
    cached: bool
    cost_usd: float  # 0 for cache hits


async def litellm_completion(
    model: str, messages: list[dict[str, str]], temperature: float, **params: Any
) -> tuple[str, float]:
    """Default completion function: one litellm call, returning text and real cost.

    ``num_retries`` makes litellm back off and retry on 429s from free tiers.
    Extra ``params`` (e.g. ``reasoning_effort``) are passed to the provider.
    """
    litellm = import_litellm()
    response = await litellm.acompletion(
        model=model, messages=messages, temperature=temperature, num_retries=3, **params
    )
    text = response.choices[0].message.content or ""
    try:
        cost = float(litellm.completion_cost(completion_response=response) or 0.0)
    except Exception:  # unknown price: the verdict is still valid
        cost = 0.0
    return text, cost


def load_prompt(kind: JudgeKind, version: str) -> str:
    path = PROMPTS_DIR / f"{kind}_{version}.txt"
    if not path.is_file():
        available = sorted(p.stem for p in PROMPTS_DIR.glob("*.txt"))
        raise JudgeError(f"judge prompt {path.name} not found (available: {available})")
    return path.read_text(encoding="utf-8")


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
# Reasoning models (e.g. qwen3) may print their thinking before the answer. That text
# can contain braces or draft scores, so it must be removed before looking for JSON.
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def parse_verdict(text: str) -> tuple[float, str]:
    """Extract ``{"score": 0..1, "reason": "..."}`` from judge output.

    Tolerates ``<think>`` blocks, code fences and chatter around the JSON (models add
    all three), but the score itself must be a real number in [0, 1]; anything else is
    a JudgeError.
    """
    cleaned = _FENCE.sub("", _THINK.sub("", text).strip())
    obj = _first_json_object(cleaned)
    if obj is None:
        raise JudgeError(f"judge output is not JSON: {text[:120]!r}")
    if "score" not in obj:
        raise JudgeError(f"judge JSON has no 'score': {obj!r}"[:200])
    raw = obj["score"]
    if isinstance(raw, bool):
        raise JudgeError(f"judge score must be a number, got {raw!r}")
    try:
        score = float(raw)
    except (TypeError, ValueError):
        raise JudgeError(f"judge score must be a number, got {raw!r}") from None
    if not 0.0 <= score <= 1.0:
        raise JudgeError(f"judge score {score} is outside [0, 1]")
    return score, str(obj.get("reason", "")).strip()


def _first_json_object(text: str) -> dict[str, Any] | None:
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text, match.start())
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


class JudgeCache:
    """One small JSON file per verdict under ``<dir>/judge/``. Corrupt files count as misses."""

    def __init__(self, directory: Path):
        self.directory = directory / "judge"

    @staticmethod
    def key(payload: dict[str, Any]) -> str:
        blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def get(self, key: str) -> dict[str, Any] | None:
        path = self.directory / f"{key}.json"
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def put(self, key: str, value: dict[str, Any]) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        final = self.directory / f"{key}.json"
        tmp = final.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(final)  # atomic: concurrent runs never see half-written files


class JudgeClient:
    def __init__(
        self,
        model: str,
        prompt_version: str = "v1",
        temperature: float = 0.0,
        *,
        cache_dir: Path | None = None,
        use_cache: bool = True,
        completion_fn: CompletionFn | None = None,
        rate_limit_rpm: float | None = None,
        reasoning_effort: str | None = None,
    ):
        self.model = model
        self.prompt_version = prompt_version
        self.temperature = temperature
        # Reasoning models think before answering: slower and more tokens. A low effort
        # keeps the judge fast and inside free-tier token limits. None = provider default.
        self.reasoning_effort = reasoning_effort
        directory = cache_dir or Path(os.environ.get("AGENTGATE_CACHE_DIR", DEFAULT_CACHE_DIR))
        self.cache = JudgeCache(directory) if use_cache else None
        self.completion_fn = completion_fn or litellm_completion
        # Cache hits never wait: only real LLM calls are paced.
        self.rate_limiter = RateLimiter(rate_limit_rpm)
        self.calls = 0
        self.cache_hits = 0

    @classmethod
    def from_config(cls, cfg: JudgeConfig, **kwargs: Any) -> JudgeClient:
        kwargs.setdefault("rate_limit_rpm", cfg.rate_limit_rpm)
        kwargs.setdefault("reasoning_effort", cfg.reasoning_effort)
        return cls(cfg.model, cfg.prompt_version, cfg.temperature, **kwargs)

    async def judge(self, kind: JudgeKind, fields: dict[str, str]) -> JudgeVerdict:
        template = load_prompt(kind, self.prompt_version)
        key = JudgeCache.key(
            {
                "model": self.model,
                "prompt_version": self.prompt_version,
                "temperature": self.temperature,
                "reasoning_effort": self.reasoning_effort,
                "kind": kind,
                "fields": fields,
            }
        )
        if self.cache and (hit := self.cache.get(key)) is not None:
            self.cache_hits += 1
            return JudgeVerdict(hit["score"], hit.get("reason", ""), cached=True, cost_usd=0.0)

        prompt = Template(template).safe_substitute(fields)
        await self.rate_limiter.acquire()
        self.calls += 1
        try:
            extra = {"reasoning_effort": self.reasoning_effort} if self.reasoning_effort else {}
            text, cost = await self.completion_fn(
                self.model, [{"role": "user", "content": prompt}], self.temperature, **extra
            )
        except Exception as e:
            raise JudgeError(f"judge call failed: {e!r}") from e
        try:
            score, reason = parse_verdict(text)
        except JudgeError as e:
            raise JudgeError(str(e), cost_usd=cost) from None  # bad output is not cached

        if self.cache:
            self.cache.put(
                key,
                {
                    "score": score,
                    "reason": reason,
                    "model": self.model,
                    "prompt_version": self.prompt_version,
                    "kind": kind,
                    "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
                },
            )
        return JudgeVerdict(score, reason, cached=False, cost_usd=cost)
