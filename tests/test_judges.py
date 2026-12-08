"""LLM judge tests. The LLM is always faked: no network, no API keys."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentgate.checks import registry
from agentgate.checks.params import PARAMS_MODELS
from agentgate.client import AgentClient
from agentgate.config import JudgeConfig
from agentgate.dataset import parse_dataset
from agentgate.judges.client import (
    JudgeCache,
    JudgeClient,
    JudgeError,
    litellm_completion,
    load_prompt,
    parse_verdict,
)
from agentgate.runner import Runner
from tests.helpers import CONFIG, ctx, response, score


class FakeLLM:
    """Async stand-in for litellm: returns scripted outputs and records prompts."""

    def __init__(self, *outputs: str, cost: float = 0.001):
        self.outputs = list(outputs)
        self.cost = cost
        self.prompts: list[str] = []
        self.temperatures: list[float] = []
        self.params: list[dict] = []

    async def __call__(self, model, messages, temperature, **params):
        self.prompts.append(messages[0]["content"])
        self.temperatures.append(temperature)
        self.params.append(params)
        out = self.outputs.pop(0) if len(self.outputs) > 1 else self.outputs[0]
        return out, self.cost


def judge(tmp_path: Path, *outputs: str, **kwargs) -> tuple[JudgeClient, FakeLLM]:
    fake = FakeLLM(*outputs)
    return JudgeClient("judge-model", cache_dir=tmp_path, completion_fn=fake, **kwargs), fake


# ----- parsing -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"score": 0.8, "reason": "ok"}', (0.8, "ok")),
        ('```json\n{"score": 1, "reason": "all supported"}\n```', (1.0, "all supported")),
        ('Sure! Here is my verdict: {"score": 0.25, "reason": "x"} Hope this helps.', (0.25, "x")),
        ('{"score": "0.5"}', (0.5, "")),
        ('{"note": {"nested": true}} then {"score": 0.0, "reason": "none"}', None),
        (
            '<think>Draft: {"score": 0.1}? No, the fee is in the context.</think>'
            '{"score": 0.9, "reason": "fee is supported"}',
            (0.9, "fee is supported"),
        ),
    ],
)
def test_parse_verdict_accepts_common_shapes(text, expected) -> None:
    if expected is None:
        # first JSON object has no score: that is an error, not a guess
        with pytest.raises(JudgeError, match="no 'score'"):
            parse_verdict(text)
    else:
        assert parse_verdict(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "The answer looks faithful, I'd give it 0.9.",
        '{"score": 1.7, "reason": "too high"}',
        '{"score": -0.1}',
        '{"score": "high"}',
        '{"score": true}',
        '{"score": null}',
        "",
    ],
)
def test_parse_verdict_rejects_bad_output(text) -> None:
    with pytest.raises(JudgeError):
        parse_verdict(text)


# ----- client + cache ------------------------------------------------------------

FIELDS = {"question": "Q?", "context": "Fee is 2%.", "answer": "The fee is 2%."}


async def test_prompt_is_rendered_and_temperature_pinned(tmp_path: Path) -> None:
    client, fake = judge(tmp_path, '{"score": 1, "reason": "ok"}')
    verdict = await client.judge("faithfulness", FIELDS)
    assert verdict.score == 1.0 and not verdict.cached and verdict.cost_usd == 0.001
    prompt = fake.prompts[0]
    assert "<context>\nFee is 2%.\n</context>" in prompt
    assert "<answer>\nThe fee is 2%.\n</answer>" in prompt
    assert "$" not in prompt.replace("$answer", "")  # every placeholder was filled
    assert fake.temperatures == [0.0]


async def test_cache_hits_on_second_run(tmp_path: Path) -> None:
    client, fake = judge(tmp_path, '{"score": 0.9, "reason": "fine"}')
    first = await client.judge("faithfulness", FIELDS)
    second = await client.judge("faithfulness", FIELDS)
    assert len(fake.prompts) == 1
    assert (first.cached, second.cached) == (False, True)
    assert second.score == 0.9 and second.cost_usd == 0.0
    assert (client.calls, client.cache_hits) == (1, 1)

    # the cache is on disk: a brand-new client (a new CI run) also hits it
    fresh, fresh_fake = judge(tmp_path, '{"score": 0.1}')
    assert (await fresh.judge("faithfulness", FIELDS)).cached
    assert fresh_fake.prompts == []


async def test_cache_key_covers_everything_that_changes_the_verdict(tmp_path: Path) -> None:
    client, fake = judge(tmp_path, '{"score": 0.9}')
    await client.judge("faithfulness", FIELDS)
    await client.judge("faithfulness", {**FIELDS, "answer": "The fee is 3%."})
    other_model, other_fake = judge(tmp_path, '{"score": 0.9}')
    other_model.model = "another-judge"
    await other_model.judge("faithfulness", FIELDS)
    assert len(fake.prompts) == 2 and len(other_fake.prompts) == 1

    base = {"model": "m", "prompt_version": "v1", "temperature": 0, "kind": "rubric", "fields": {}}
    assert JudgeCache.key(base) != JudgeCache.key({**base, "prompt_version": "v2"})


async def test_bad_json_is_error_and_not_cached(tmp_path: Path) -> None:
    client, fake = judge(tmp_path, "I think it is good", '{"score": 0.7}')
    with pytest.raises(JudgeError) as exc:
        await client.judge("faithfulness", FIELDS)
    assert exc.value.cost_usd == 0.001  # we still paid for the bad answer
    verdict = await client.judge("faithfulness", FIELDS)  # retried, not served from cache
    assert verdict.score == 0.7 and not verdict.cached
    assert len(fake.prompts) == 2


async def test_cache_can_be_disabled(tmp_path: Path) -> None:
    client, fake = judge(tmp_path, '{"score": 0.7}', use_cache=False)
    await client.judge("rubric", {"question": "q", "rubric": "r", "answer": "a"})
    await client.judge("rubric", {"question": "q", "rubric": "r", "answer": "a"})
    assert len(fake.prompts) == 2


async def test_corrupt_cache_file_is_a_miss(tmp_path: Path) -> None:
    client, _fake = judge(tmp_path, '{"score": 0.6}')
    await client.judge("faithfulness", FIELDS)
    for f in (tmp_path / "judge").glob("*.json"):
        f.write_text("{broken")
    assert not (await client.judge("faithfulness", FIELDS)).cached


async def test_provider_failure_becomes_judge_error(tmp_path: Path) -> None:
    async def down(*_):
        raise ConnectionError("provider down")

    client = JudgeClient("m", cache_dir=tmp_path, completion_fn=down)
    with pytest.raises(JudgeError, match="provider down"):
        await client.judge("faithfulness", FIELDS)


def test_prompts_exist_and_unknown_version_fails() -> None:
    for kind in ("faithfulness", "rubric"):
        assert "$answer" in load_prompt(kind, "v1")
    with pytest.raises(JudgeError, match="not found"):
        load_prompt("faithfulness", "v99")


def test_from_config(tmp_path: Path) -> None:
    client = JudgeClient.from_config(
        JudgeConfig(model="gpt-4o-mini", prompt_version="v1"), cache_dir=tmp_path
    )
    assert (client.model, client.prompt_version, client.temperature) == ("gpt-4o-mini", "v1", 0.0)


async def test_litellm_adapter_extracts_text_and_cost(monkeypatch: pytest.MonkeyPatch) -> None:
    import litellm

    class Msg:
        content = '{"score": 1}'

    class Choice:
        message = Msg()

    class Resp:
        choices = (Choice(),)

    seen = {}

    async def fake_acompletion(**kwargs):
        seen.update(kwargs)
        return Resp()

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    monkeypatch.setattr(litellm, "completion_cost", lambda completion_response: 0.0042)
    text, cost = await litellm_completion("gpt-4o-mini", [{"role": "user", "content": "x"}], 0.0)
    assert (text, cost) == ('{"score": 1}', 0.0042)
    assert seen["temperature"] == 0.0 and seen["model"] == "gpt-4o-mini"


# ----- scorers -------------------------------------------------------------------


def test_all_check_types_now_have_scorers() -> None:
    assert registry.registered_types() == set(PARAMS_MODELS)


def judged(tmp_path: Path, output: str, check: dict, resp=None):
    client, fake = judge(tmp_path, output)
    return score(check, resp, ctx(judge=client)), fake


def test_faithfulness_pass_and_fail(tmp_path: Path) -> None:
    ok, _ = judged(
        tmp_path / "a",
        '{"score": 0.9, "reason": "supported"}',
        {"type": "faithfulness", "min": 0.8},
    )
    assert ok.status == "pass" and ok.score == 0.9 and ok.cost_usd == 0.001
    bad, _ = judged(
        tmp_path / "b",
        '{"score": 0.41, "reason": "invented fee"}',
        {"type": "faithfulness", "min": 0.8},
    )
    assert bad.status == "fail"
    assert bad.detail == "faithfulness 0.41 < 0.8: invented fee"


def test_faithfulness_skipped_without_context(tmp_path: Path) -> None:
    r, fake = judged(
        tmp_path,
        '{"score": 1}',
        {"type": "faithfulness", "min": 0.8},
        response(retrieved_context=None),
    )
    assert r.status == "skipped"
    assert fake.prompts == []  # no money spent on a check that cannot run


def test_judge_bad_json_is_error_not_pass(tmp_path: Path) -> None:
    r, _ = judged(tmp_path, "looks great!", {"type": "faithfulness", "min": 0.1})
    assert r.status == "error"
    assert r.cost_usd == 0.001


def test_llm_judge_uses_rubric(tmp_path: Path) -> None:
    r, fake = judged(
        tmp_path,
        '{"score": 0.5, "reason": "half"}',
        {"type": "llm_judge", "rubric": "Mentions OTP and the 50,000 limit", "min": 0.7},
    )
    assert r.status == "fail"
    assert "<rubric>\nMentions OTP and the 50,000 limit\n</rubric>" in fake.prompts[0]


def test_judge_check_without_judge_is_error() -> None:
    assert score({"type": "llm_judge", "rubric": "r", "min": 0.5}).status == "error"


# ----- runner integration --------------------------------------------------------


async def test_runner_counts_judge_cost_and_uses_cache(asgi_transport, tmp_path: Path) -> None:
    ds = parse_dataset(
        {
            "version": 1,
            "cases": [
                {
                    "id": "otp",
                    "input": "Do transfers above 50,000 need OTP?",
                    "checks": [{"type": "faithfulness", "min": 0.8}],
                }
            ],
        }
    )
    cfg = CONFIG.with_overrides(concurrency=1, runs_per_case=3)

    async def run_once():
        client, fake = judge(tmp_path, json.dumps({"score": 0.95, "reason": "grounded"}))
        agent = AgentClient("http://mock/chat", transport=asgi_transport("good"))
        return await Runner(cfg, ds, client=agent, judge=client).run(), fake

    first, _ = await run_once()
    assert first.cases[0].passed
    # same answer 3 times: 1 real call, 2 cache hits
    assert (first.summary.judge_calls, first.summary.judge_cache_hits) == (1, 2)
    assert first.summary.judge_cost_usd == pytest.approx(0.001)

    second, fake2 = await run_once()  # a re-run (e.g. CI retry) is free
    assert (second.summary.judge_calls, second.summary.judge_cache_hits) == (0, 3)
    assert second.summary.judge_cost_usd == 0
    assert fake2.prompts == []


def test_runner_builds_judge_from_config(asgi_transport) -> None:
    cfg = CONFIG.with_overrides(judge={"model": "gpt-4o-mini"})
    ds = parse_dataset(
        {
            "version": 1,
            "cases": [{"id": "x", "input": "q", "checks": [{"type": "faithfulness", "min": 0.5}]}],
        }
    )
    runner = Runner(cfg, ds, client=AgentClient("http://mock/chat", transport=asgi_transport()))
    assert isinstance(runner.judge, JudgeClient)
    assert runner.judge.model == "gpt-4o-mini"


async def test_judge_rate_limit_applies_to_real_calls_only(tmp_path: Path) -> None:
    client, fake = judge(tmp_path, '{"score": 0.9}', rate_limit_rpm=60)
    waits: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        waits.append(seconds)

    client.rate_limiter._sleep = fake_sleep
    await client.judge("faithfulness", FIELDS)
    await client.judge("faithfulness", {**FIELDS, "answer": "other"})
    await client.judge("faithfulness", FIELDS)  # cache hit: no slot needed
    assert len(fake.prompts) == 2
    assert len(waits) == 1


def test_from_config_uses_judge_rate_limit(tmp_path: Path) -> None:
    cfg = JudgeConfig(model="groq/openai/gpt-oss-20b", rate_limit_rpm=12)
    assert JudgeClient.from_config(cfg, cache_dir=tmp_path).rate_limiter.rpm == 12


async def test_reasoning_effort_is_sent_and_part_of_cache_key(tmp_path: Path) -> None:
    low, low_fake = judge(tmp_path, '{"score": 0.9}', reasoning_effort="none")
    await low.judge("faithfulness", FIELDS)
    assert low_fake.params == [{"reasoning_effort": "none"}]

    default, default_fake = judge(tmp_path, '{"score": 0.9}')
    await default.judge("faithfulness", FIELDS)  # different setting -> not served from cache
    assert default_fake.params == [{}]  # nothing extra sent when unset


def test_from_config_passes_reasoning_effort(tmp_path: Path) -> None:
    cfg = JudgeConfig(model="groq/qwen/qwen3.8-27b", reasoning_effort="none")
    assert JudgeClient.from_config(cfg, cache_dir=tmp_path).reasoning_effort == "none"
