from pathlib import Path

import pytest

from agentgate.checks.params import AnswerContains, ModelUsed
from agentgate.dataset import DatasetError, load_dataset, parse_dataset
from tests.conftest import EVALS_DIR


def ds(*checks: dict, cases: list | None = None, version: int = 1) -> dict:
    return {
        "version": version,
        "cases": cases or [{"id": "c1", "input": "q", "checks": list(checks)}],
    }


def test_fixture_dataset_loads() -> None:
    d = load_dataset(EVALS_DIR / "golden.json")
    assert len(d.cases) == 3
    first = d.cases[0].checks[0]
    assert isinstance(first.args, AnswerContains)
    assert first.args.value == "OTP"
    assert first.args.case_sensitive is False
    assert not d.uses_judge()


def test_model_used_in_uses_alias() -> None:
    d = parse_dataset(ds({"type": "model_used", "in": ["small", "large"]}))
    args = d.cases[0].checks[0].args
    assert isinstance(args, ModelUsed)
    assert args.allowed == ["small", "large"]


@pytest.mark.parametrize(
    ("check", "fragment"),
    [
        ({"type": "answer_contans", "value": "x"}, "unknown check type 'answer_contans'"),
        ({"type": "answer_contains"}, "bad params for check 'answer_contains': value"),
        ({"type": "answer_contains", "value": "x", "vlaue": 1}, "vlaue: Extra inputs"),
        ({"type": "model_used"}, "exactly one of 'equals' or 'in'"),
        ({"type": "model_used", "equals": "a", "in": ["b"]}, "exactly one"),
        ({"type": "answer_matches", "regex": "(unclosed"}, "invalid regex"),
        ({"type": "faithfulness", "min": 1.5}, "less than or equal to 1"),
        ({"type": "steps_order", "sequence": []}, "at least 1 item"),
    ],
)
def test_bad_checks_have_friendly_errors(check: dict, fragment: str) -> None:
    with pytest.raises(DatasetError) as exc:
        parse_dataset(ds(check))
    assert fragment in str(exc.value)
    assert "cases.0.checks.0" in str(exc.value)


def test_duplicate_ids_rejected() -> None:
    case = {"id": "same", "input": "q", "checks": [{"type": "steps_include", "value": "x"}]}
    with pytest.raises(DatasetError, match="duplicate case ids: same"):
        parse_dataset(ds(cases=[case, case]))


def test_structural_errors() -> None:
    with pytest.raises(DatasetError, match="version 2 is not supported"):
        parse_dataset(ds({"type": "steps_include", "value": "x"}, version=2))
    with pytest.raises(DatasetError, match="cases"):
        parse_dataset({"version": 1, "cases": []})
    with pytest.raises(DatasetError, match="checks"):
        parse_dataset(ds(cases=[{"id": "c", "input": "q", "checks": []}]))
    with pytest.raises(DatasetError, match="id"):
        parse_dataset(ds(cases=[{"id": "has space", "input": "q", "checks": [{"type": "x"}]}]))


def test_uses_judge() -> None:
    assert parse_dataset(ds({"type": "faithfulness", "min": 0.8})).uses_judge()


def test_file_errors(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="not found"):
        load_dataset(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(DatasetError, match="not valid JSON"):
        load_dataset(bad)


def test_describe_is_readable() -> None:
    d = parse_dataset(ds({"type": "answer_contains", "value": "OTP"}))
    assert d.cases[0].checks[0].describe() == "answer_contains(value='OTP')"
