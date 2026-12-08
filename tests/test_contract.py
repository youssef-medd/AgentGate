import copy

import pytest

from agentgate.contract import (
    CONTRACT_VERSION,
    ContractViolation,
    missing_optional_fields,
    parse_chat_response,
    parse_health_response,
)

FULL = {
    "answer": "Yes. Transfers above 50,000 require OTP verification.",
    "metadata": {
        "contract_version": "1",
        "model": "gpt-4o-mini",
        "models_used": ["gpt-4o-mini"],
        "tokens": {"input": 812, "output": 64},
        "cost_usd": 0.00016,
        "latency_ms": 1430,
        "steps": ["classify", "retrieve", "answer", "validate"],
        "retrieved_docs": ["faq/transfers.md"],
        "retrieved_context": "Transfers above 50,000 require OTP.",
        "trace_id": "abc",
    },
}

MINIMAL = {
    "answer": "Hi",
    "metadata": {
        "contract_version": "1",
        "model": "m",
        "tokens": {"input": 1, "output": 2},
        "latency_ms": 3,
        "steps": [],
    },
}


def test_full_response_parses() -> None:
    resp = parse_chat_response(FULL)
    assert resp.metadata.tokens.total == 876
    assert resp.metadata.retrieved_docs == ["faq/transfers.md"]
    assert missing_optional_fields(resp) == []


def test_minimal_response_is_valid_but_reports_missing_optionals() -> None:
    resp = parse_chat_response(MINIMAL)
    assert set(missing_optional_fields(resp)) == {
        "models_used",
        "cost_usd",
        "retrieved_docs",
        "retrieved_context",
        "trace_id",
    }


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        (("answer",), "missing required field 'answer'"),
        (("metadata", "steps"), "missing required field 'metadata.steps'"),
        (("metadata", "model"), "missing required field 'metadata.model'"),
        (("metadata", "tokens", "input"), "missing required field 'metadata.tokens.input'"),
        (("metadata", "latency_ms"), "missing required field 'metadata.latency_ms'"),
        (("metadata", "contract_version"), "missing required field 'metadata.contract_version'"),
    ],
)
def test_missing_required_field_is_a_violation(path: tuple[str, ...], expected: str) -> None:
    data = copy.deepcopy(FULL)
    target = data
    for key in path[:-1]:
        target = target[key]
    del target[path[-1]]
    with pytest.raises(ContractViolation) as exc:
        parse_chat_response(data)
    assert expected in exc.value.problems


def test_wrong_types_are_violations() -> None:
    data = copy.deepcopy(FULL)
    data["metadata"]["tokens"]["input"] = -5
    data["metadata"]["steps"] = "classify"
    with pytest.raises(ContractViolation) as exc:
        parse_chat_response(data)
    assert len(exc.value.problems) == 2


def test_wrong_contract_version_is_a_violation() -> None:
    data = copy.deepcopy(FULL)
    data["metadata"]["contract_version"] = "2"
    with pytest.raises(ContractViolation, match="speaks version '1'"):
        parse_chat_response(data)


def test_unknown_extra_fields_are_ignored() -> None:
    data = copy.deepcopy(FULL)
    data["metadata"]["future_field"] = {"x": 1}
    data["extra"] = True
    assert parse_chat_response(data).answer.startswith("Yes")


def test_non_object_body_is_a_violation() -> None:
    with pytest.raises(ContractViolation):
        parse_chat_response(["not", "an", "object"])


def test_health_valid_and_invalid() -> None:
    ok = {"status": "ok", "contract_version": CONTRACT_VERSION, "agent": "a", "version": "sha"}
    assert parse_health_response(ok).agent == "a"
    with pytest.raises(ContractViolation):
        parse_health_response({**ok, "status": "degraded"})
    with pytest.raises(ContractViolation, match="speaks version"):
        parse_health_response({**ok, "contract_version": "9"})
