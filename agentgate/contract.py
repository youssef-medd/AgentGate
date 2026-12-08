"""The contract between an agent and AgentGate.

The platform never imports agent code. Everything it knows about an agent comes
through two HTTP endpoints whose shapes are defined here:

- ``GET /health`` -> :class:`HealthResponse`
- ``POST /chat``  -> :class:`ChatResponse`

Required fields are what scoring cannot work without. Optional fields unlock
extra checks; when they are missing those checks are *skipped*, not failed, so a
simple agent can still plug in. The contract is versioned so it can evolve
without silently breaking agents written against an older shape.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

CONTRACT_VERSION = "1"

# Optional metadata fields and the checks that depend on them (used for warnings).
OPTIONAL_METADATA_FIELDS: tuple[str, ...] = (
    "models_used",
    "cost_usd",
    "retrieved_docs",
    "retrieved_context",
    "trace_id",
)


class ContractViolation(Exception):
    """The agent answered, but not in the shape the contract requires.

    This is fatal for a run: scores computed from a malformed response would be
    meaningless, so we stop and tell the agent owner exactly what is wrong.
    """

    def __init__(self, where: str, problems: list[str]):
        self.where = where
        self.problems = problems
        lines = "\n".join(f"  - {p}" for p in problems)
        super().__init__(f"Contract violation in {where}:\n{lines}")


class _Model(BaseModel):
    # Agents may send extra fields (forward compatibility); we just ignore them.
    model_config = ConfigDict(extra="ignore", protected_namespaces=())


class Tokens(_Model):
    input: int = Field(ge=0, description="Prompt tokens, from the provider's usage numbers.")
    output: int = Field(ge=0, description="Completion tokens, from the provider's usage numbers.")

    @property
    def total(self) -> int:
        return self.input + self.output


class ChatMetadata(_Model):
    # Required
    contract_version: str
    model: str = Field(min_length=1, description="Main model that produced the answer.")
    tokens: Tokens
    latency_ms: float = Field(ge=0, description="Agent-side latency (the platform also measures).")
    steps: list[str] = Field(description="Names of the steps the agent executed, in order.")
    # Optional
    models_used: list[str] | None = None
    cost_usd: float | None = Field(default=None, ge=0)
    retrieved_docs: list[str] | None = None
    retrieved_context: str | None = None
    trace_id: str | None = None


class ChatRequest(_Model):
    input: str = Field(min_length=1)
    session_id: str | None = None


class ChatResponse(_Model):
    answer: str
    metadata: ChatMetadata


class HealthResponse(_Model):
    status: Literal["ok"]
    contract_version: str
    agent: str = Field(min_length=1)
    version: str = Field(min_length=1, description="Usually the git SHA of the deployed code.")


def _format_errors(err: ValidationError) -> list[str]:
    """Turn pydantic errors into short, human-readable lines."""
    problems = []
    for e in err.errors():
        path = ".".join(str(p) for p in e["loc"]) or "<root>"
        if e["type"] == "missing":
            problems.append(f"missing required field '{path}'")
        else:
            problems.append(f"'{path}': {e['msg']} (got {e.get('input')!r})")
    return problems


def _check_version(where: str, version: str) -> None:
    if version != CONTRACT_VERSION:
        raise ContractViolation(
            where,
            [
                f"contract_version is '{version}', but this AgentGate speaks version "
                f"'{CONTRACT_VERSION}'"
            ],
        )


def parse_chat_response(data: Any) -> ChatResponse:
    """Validate a raw ``/chat`` JSON body, raising :class:`ContractViolation` on problems."""
    try:
        resp = ChatResponse.model_validate(data)
    except ValidationError as err:
        raise ContractViolation("POST /chat response", _format_errors(err)) from err
    _check_version("POST /chat response", resp.metadata.contract_version)
    return resp


def parse_health_response(data: Any) -> HealthResponse:
    """Validate a raw ``/health`` JSON body, raising :class:`ContractViolation` on problems."""
    try:
        health = HealthResponse.model_validate(data)
    except ValidationError as err:
        raise ContractViolation("GET /health response", _format_errors(err)) from err
    _check_version("GET /health response", health.contract_version)
    return health


def missing_optional_fields(resp: ChatResponse) -> list[str]:
    """Names of optional metadata fields the agent did not send.

    Checks that need these fields will be marked ``skipped``; we surface the list
    as a warning so agent owners know which checks they are not getting.
    """
    return [name for name in OPTIONAL_METADATA_FIELDS if getattr(resp.metadata, name) is None]
