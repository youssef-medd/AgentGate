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
