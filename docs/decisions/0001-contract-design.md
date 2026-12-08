# ADR 0001: The agent contract

**Status:** accepted

## Context

AgentGate must evaluate any LLM agent, whatever its language or framework (LangGraph, plain Python,
someone else's open-source agent). If the platform imported agent code, every new agent would mean
platform changes, and a dependency clash between two agents could break both. We also need more than
the answer text: to gate on cost, latency and *how* the agent reached its answer (which model, which
steps, which documents), the agent has to report that data in a predictable shape.

## Decision

- Agents are black boxes behind HTTP: `GET /health` and `POST /chat`. The platform never imports agent code.
- The `/chat` response is `{answer, metadata}`. Metadata fields are split into:
  - **required** (`contract_version`, `model`, `tokens.input/output`, `latency_ms`, `steps`): the minimum
    needed to score quality, cost and trajectory. Missing one is a **contract violation** and stops the run,
    because scores computed from malformed data would be misleading.
  - **optional** (`models_used`, `cost_usd`, `retrieved_docs`, `retrieved_context`, `trace_id`): unlock extra
    checks. When missing, dependent checks are **skipped with a warning**, so a simple agent can plug in
    without faking data.
- Unknown extra fields are ignored (forward compatibility: agents may send more than we read).
- The contract carries an explicit `contract_version` (`"1"`). A mismatch is a violation with a clear message.
- Token counts must come from the provider's usage numbers. If `cost_usd` is absent, the platform computes it
  from tokens using litellm's price table.
- The platform measures **client-side latency** itself and gates on it; the agent's own `latency_ms` is stored
  for comparison only.
- Check parameters are a closed, validated vocabulary (`agentgate/checks/params.py`). Unknown types or typo'd
  parameters are errors at load time, not silently ignored.

## Consequences

- Any agent in any language can be evaluated; demo agent B (plain Python) proves it with zero platform changes.
- Agent owners must add a small amount of instrumentation (steps, tokens). `agentgate validate-contract` makes
  this easy to check.
- Changing a required field later means bumping `CONTRACT_VERSION`, and old agents fail loudly instead of
  being scored wrongly. Adding an optional field is backwards compatible.
- Network overhead per call (milliseconds) is negligible next to LLM latency (seconds).
