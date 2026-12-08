"""Golden dataset (``golden.json``) models and loading.

A golden set is an agent's "tests": questions plus the checks each answer must
pass. Each check is ``{"type": "...", <params>}``; the params are validated
against the check vocabulary in :mod:`agentgate.checks.params`.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationError, model_validator

from agentgate.checks.params import JUDGE_CHECK_TYPES, PARAMS_MODELS, CheckParams

SUPPORTED_DATASET_VERSIONS = (1,)


class DatasetError(Exception):
    """The golden set file is missing, not JSON, or does not match the schema."""


class CheckSpec(BaseModel):
    """One check in a case. Stored as ``type`` + ``params``; typed params via :attr:`args`."""

    model_config = ConfigDict(extra="forbid")

    type: str
    params: dict[str, Any] = Field(default_factory=dict)
    _args: CheckParams = PrivateAttr()

    @model_validator(mode="before")
    @classmethod
    def _collect_params(cls, data: Any) -> Any:
        # Golden files write params inline: {"type": "x", "value": 1}. Fold them into `params`.
        if isinstance(data, dict) and "params" not in data:
            data = dict(data)
            check_type = data.pop("type", None)
            return {"type": check_type, "params": data}
        return data

    @model_validator(mode="after")
    def _validate_params(self) -> CheckSpec:
        model = PARAMS_MODELS.get(self.type)
        if model is None:
            known = ", ".join(sorted(PARAMS_MODELS))
            raise ValueError(f"unknown check type '{self.type}'. Known types: {known}")
        try:
            self._args = model.model_validate(self.params)
        except ValidationError as err:
            details = "; ".join(
                f"{'.'.join(str(p) for p in e['loc']) or 'params'}: {e['msg']}"
                for e in err.errors()
            )
            raise ValueError(f"bad params for check '{self.type}': {details}") from None
        return self

    @property
    def args(self) -> CheckParams:
        """The validated, typed parameters (e.g. ``AnswerContains``)."""
        return self._args

    def describe(self) -> str:
        """Short label for reports, e.g. ``answer_contains(value='OTP')``."""
        inner = ", ".join(f"{k}={v!r}" for k, v in self.params.items())
        return f"{self.type}({inner})"


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.\-]*$")
    input: str = Field(min_length=1)
    tags: list[str] = Field(default_factory=list)
    checks: list[CheckSpec] = Field(min_length=1)


class Dataset(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: int
    cases: list[Case] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate(self) -> Dataset:
        if self.version not in SUPPORTED_DATASET_VERSIONS:
            raise ValueError(
                f"dataset version {self.version} is not supported "
                f"(supported: {SUPPORTED_DATASET_VERSIONS})"
            )
        counts = Counter(c.id for c in self.cases)
        dupes = sorted(case_id for case_id, n in counts.items() if n > 1)
        if dupes:
            raise ValueError(f"duplicate case ids: {', '.join(dupes)}")
        return self

    def check_types_used(self) -> set[str]:
        return {chk.type for case in self.cases for chk in case.checks}

    def uses_judge(self) -> bool:
        return bool(self.check_types_used() & JUDGE_CHECK_TYPES)


def _friendly(err: ValidationError, source: str) -> str:
    lines = []
    for e in err.errors():
        loc = ".".join(str(p) for p in e["loc"]) or "<root>"
        msg = e["msg"].removeprefix("Value error, ")
        lines.append(f"  - {loc}: {msg}")
    return f"Invalid dataset {source}:\n" + "\n".join(lines)


def parse_dataset(data: Any, source: str = "<data>") -> Dataset:
    try:
        return Dataset.model_validate(data)
    except ValidationError as err:
        raise DatasetError(_friendly(err, source)) from err


def load_dataset(path: str | Path) -> Dataset:
    path = Path(path)
    if not path.is_file():
        raise DatasetError(f"Dataset file not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise DatasetError(f"Dataset {path} is not valid JSON: {e}") from e
    return parse_dataset(data, source=str(path))
