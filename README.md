# AgentGate

**An eval-gated CI/CD platform for LLM agents.** It catches quality, cost and latency regressions
before deploy, with canary releases, auto-rollback and nightly drift detection.

**Runs on a 100% free stack:** GitHub Actions (public repo), free-tier LLM APIs (Groq, Gemini) or local
Ollama, Kubernetes in Docker (kind), Argo Rollouts and Terraform. No credit card anywhere.

> Work in progress, built phase by phase. Done so far: the agent contract, config/dataset validation, the eval
> runner (N runs per case, concurrency, request budget, rate limiting), statistics (Wilson CI, p95) and LLM
> judges with caching. See [docs/learning-log.md](docs/learning-log.md).

## Why

When someone changes an AI agent's prompt, model or code, the agent can quietly get worse: wrong
answers, invented facts, slower responses, higher cost. Unit tests don't catch this, because LLM
output is probabilistic. AgentGate asks an agent a golden set of questions on every pull request,
scores the answers (correctness, faithfulness, latency, cost, and the path the agent took), compares
them with a stored baseline, and blocks the change if anything got worse.

It is **agent-agnostic**: any agent that implements a small HTTP contract (`GET /health`, `POST /chat`)
can plug in.

## Architecture

![AgentGate architecture](docs/architecture.svg)

How a run flows:

1. **The agent owner writes data, not code:** `config.yaml` (where the agent lives, runs per case, limits,
   judge model) and `golden.json` (test questions plus the checks each answer must pass).
2. **The CLI** (`agentgate run`, `validate-contract`, `validate-dataset`) hands the config to the **runner**,
   which asks every question N times (default 3) in parallel lanes, under a hard request budget.
3. **A rate limiter** spaces calls to stay under the provider's free-tier requests-per-minute limit, and the
   **HTTP client** retries 429/5xx responses (honouring `Retry-After`) and measures client-side latency.
4. **Your agent** answers over the contract: `GET /health` and `POST /chat` (answer plus metadata: model,
   tokens, steps, retrieved docs). It can be written in any language or framework.
5. **The contract check** stops the run if a required field is missing; a missing optional field only skips
   the checks that need it.
6. **Checks (12 types)** score each answer: text (contains, not contains, regex), trajectory (docs read,
   model used, steps and their order), budget (latency, tokens, cost) and LLM judges (faithfulness, rubric).
   The judge is a different, pinned model at temperature 0, and its verdicts are cached on disk.
7. **Statistics** turn runs into verdicts: a case passes at 2 of 3 runs, flaky cases are listed, the suite
   pass rate gets a 95% Wilson interval, and latency is reported as p50/p95. Output: `results.json` and a
   console report.

Planned (not built yet): baseline comparison with a PR comment that blocks the merge, canary deploys on
kind + Argo Rollouts + Terraform with auto-rollback, and a nightly drift check with alerts.

## Quick start

```bash
make setup   # install deps (uv) and git hooks
make lint
make test    # no network, no API keys needed
```

## Repository layout

| Path | What |
|---|---|
| `agentgate/` | The generic platform (contract, runner, checks, stats, judges) |
| `agents/` | Demo agents that plug into the platform |
| `tests/` | Platform tests (offline, mocked) |
| `docs/` | Architecture, contract guide, ADRs, learning log |
