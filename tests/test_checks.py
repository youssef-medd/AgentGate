"""Unit tests for every non-judge scorer, plus the registry."""

import pytest

from agentgate.checks import registry
from agentgate.checks.params import JUDGE_CHECK_TYPES, PARAMS_MODELS
from agentgate.checks.trajectory import is_subsequence, normalize_model
from tests.helpers import ctx, response, score

# ----- text ----------------------------------------------------------------------


def test_answer_contains_case_insensitive_by_default() -> None:
    assert score({"type": "answer_contains", "value": "otp"}).status == "pass"


def test_answer_contains_case_sensitive() -> None:
    r = score({"type": "answer_contains", "value": "otp", "case_sensitive": True})
    assert r.status == "fail"
    assert "'otp' not in answer" in r.detail


def test_answer_not_contains() -> None:
    resp = response("Water damage is covered for free.")
    bad = score({"type": "answer_not_contains", "value": "for free"}, resp)
    assert bad.status == "fail" and "forbidden" in bad.detail
    assert score({"type": "answer_not_contains", "value": "fee"}, resp).status == "pass"


def test_answer_matches() -> None:
    resp = response("The limit is 50,000 EUR per day.")
    assert score({"type": "answer_matches", "regex": r"\d{2},\d{3}"}, resp).status == "pass"
    assert score({"type": "answer_matches", "regex": "^the"}, resp).status == "fail"
    assert (
        score({"type": "answer_matches", "regex": "^the", "ignore_case": True}, resp).status
        == "pass"
    )


def test_failure_detail_truncates_long_answers() -> None:
    r = score({"type": "answer_contains", "value": "zzz"}, response("word " * 100))
    assert r.detail.endswith("...'")
    assert len(r.detail) < 150


# ----- trajectory ----------------------------------------------------------------


def test_must_retrieve() -> None:
    assert score({"type": "must_retrieve", "doc": "faq/transfers.md"}).status == "pass"
    assert score({"type": "must_retrieve", "doc": "./FAQ\\transfers.md"}).status == "pass"
    assert score({"type": "must_retrieve", "doc": "faq/cards.md"}).status == "fail"


def test_must_retrieve_skipped_without_docs() -> None:
    r = score({"type": "must_retrieve", "doc": "x"}, response(retrieved_docs=None))
    assert r.status == "skipped"
    assert "retrieved_docs" in r.detail


def test_model_used_with_roles_and_literals() -> None:
    assert score({"type": "model_used", "equals": "small"}).status == "pass"
    assert score({"type": "model_used", "equals": "gpt-4o-mini"}).status == "pass"
    assert score({"type": "model_used", "in": ["large", "small"]}).status == "pass"
    # litellm provider prefix is ignored
    assert (
        score(
            {"type": "model_used", "equals": "small"}, response(model="openai/gpt-4o-mini")
        ).status
        == "pass"
    )


def test_model_used_failure_names_the_role() -> None:
    r = score({"type": "model_used", "equals": "small"}, response(model="gpt-4o"))
    assert r.status == "fail"
    assert r.detail == "model_used: large != small"


def test_steps_include() -> None:
    assert score({"type": "steps_include", "value": "retrieve"}).status == "pass"
    r = score({"type": "steps_include", "value": "run_sql"})
    assert r.status == "fail" and "run_sql" in r.detail


@pytest.mark.parametrize(
    ("sequence", "steps", "expected"),
    [
        (["a", "c"], ["a", "b", "c"], True),
        (["a", "b", "c"], ["a", "b", "c"], True),
        (["c", "a"], ["a", "b", "c"], False),
        (["a", "a"], ["a", "b"], False),
        (["a", "a"], ["a", "b", "a"], True),
        (["x"], [], False),
    ],
)
def test_is_subsequence(sequence, steps, expected) -> None:
    assert is_subsequence(sequence, steps) is expected


def test_steps_order() -> None:
    assert score({"type": "steps_order", "sequence": ["classify", "answer"]}).status == "pass"
    assert score({"type": "steps_order", "sequence": ["answer", "retrieve"]}).status == "fail"


def test_normalize_model() -> None:
    assert normalize_model("openai/GPT-4o-mini") == "gpt-4o-mini"
    assert normalize_model("gemini/gemini-2.0-flash") == "gemini-2.0-flash"


# ----- budget --------------------------------------------------------------------


def test_max_latency_uses_client_latency() -> None:
    assert (
        score({"type": "max_latency_ms", "value": 200}, context=ctx(latency_ms=150)).status
        == "pass"
    )
    r = score({"type": "max_latency_ms", "value": 200}, context=ctx(latency_ms=250))
    assert r.status == "fail" and "250 ms > 200 ms" in r.detail
    assert (
        score({"type": "max_latency_ms", "value": 1}, context=ctx(latency_ms=None)).status
        == "skipped"
    )


def test_max_tokens() -> None:
    assert score({"type": "max_tokens", "value": 120}).status == "pass"  # 100 + 20
    assert score({"type": "max_tokens", "value": 119}).status == "fail"


def test_max_cost() -> None:
    assert (
        score({"type": "max_cost_usd", "value": 0.001}, context=ctx(cost=0.0005)).status == "pass"
    )
    assert score({"type": "max_cost_usd", "value": 0.001}, context=ctx(cost=0.002)).status == "fail"
    assert (
        score({"type": "max_cost_usd", "value": 0.001}, context=ctx(cost=None)).status == "skipped"
    )


# ----- registry ------------------------------------------------------------------


def test_every_non_judge_type_has_a_scorer() -> None:
    assert set(PARAMS_MODELS) - JUDGE_CHECK_TYPES <= registry.registered_types()


def test_crashing_scorer_becomes_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_):
        raise RuntimeError("kaboom")

    monkeypatch.setitem(registry._SCORERS, "max_tokens", boom)
    r = score({"type": "max_tokens", "value": 1})
    assert r.status == "error"
    assert "kaboom" in r.detail
    assert r.check == "max_tokens(value=1)"


def test_register_rejects_unknown_type() -> None:
    with pytest.raises(ValueError, match="no params model"):
        registry.register("not_a_type")
