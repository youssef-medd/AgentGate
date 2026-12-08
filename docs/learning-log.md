# Learning log

One entry per phase: what was built, how to run it, key concepts, and interview questions.

---

## Phase 0: Project setup

**What was built**
- A `uv` Python project (`pyproject.toml` + `uv.lock`) with the package `agentgate/` and a CLI entry point `agentgate`.
- `ruff` for linting and formatting, `pytest` (+ `pytest-asyncio`, `respx`) for tests, `pre-commit` hooks.
- `Makefile` targets: `setup`, `lint`, `format`, `test`.
- `.env.example` (committed placeholders) and `.gitignore` (real `.env` never committed).
- The empty folder skeleton for later phases.

**Run it yourself**
```bash
make setup
make lint
make test
uv run agentgate version
```

**Key concepts**
1. **Lockfile = reproducibility.** `uv.lock` pins every transitive dependency to an exact version and hash.
   CI and your laptop install the same bits, so a test that passes locally passes in CI.
2. **One command per job.** `make test` is what humans and CI both call. If CI used a different command than you,
   CI would test something you never tested.
3. **Secrets hygiene.** Keys live in `.env` (ignored) locally and in GitHub Actions secrets in CI. `.env.example`
   documents which variables exist without leaking values. `pre-commit` runs `detect-private-key` as a last guard.

**Interview questions**
- Why use a lockfile instead of just `requirements.txt` with `>=` versions?
- How do you keep API keys out of git, locally and in CI?
- What does a pre-commit hook do, and why is it not a replacement for CI checks?

---

## Phase 1: Contract, config and dataset schemas

**What was built**
- `agentgate/contract.py`: pydantic models for `GET /health` and `POST /chat` (`CONTRACT_VERSION = "1"`),
  with friendly `ContractViolation` errors and `missing_optional_fields()`.
- `agentgate/config.py`: `config.yaml` model (strict: typos are errors), `${VAR:-default}` env expansion,
  role → model mapping (`models: {small: ..., large: ...}`), dataset path resolution.
- `agentgate/dataset.py` + `agentgate/checks/params.py`: `golden.json` model and the 12 check types' parameters.
- `agentgate/client.py`: async HTTP client (retries for 429/5xx/network, no retries for 4xx, client-side latency).
- CLI: `agentgate validate-contract` and `agentgate validate-dataset`.
- `tests/fixtures/mock_agent.py`: a fake contract-following agent with "broken" modes for tests.
- ADR 0001 (contract design).

**Run it yourself**
```bash
make test
# terminal 1: start the mock agent
uv run uvicorn tests.fixtures.mock_agent:app --port 8999
# terminal 2
uv run agentgate validate-contract --endpoint http://127.0.0.1:8999/chat
uv run agentgate validate-dataset --config tests/fixtures/evals/config.yaml
# see a violation: restart the mock with MOCK_AGENT_MODE=missing_required
```

**Key concepts**
1. **Generic engine vs app-specific data.** Like pytest: pytest knows nothing about your app; your tests do.
   `agentgate/` is the engine (load, call, score, compare). Each agent brings only data: `config.yaml`
   (where it lives, gates) and `golden.json` (questions + checks). Adding agent #2 must not touch `agentgate/`.
2. **A contract is an interface over HTTP.** The platform depends on the *shape* of the response, not on
   the agent's code. Required fields = what scoring cannot live without (violation = stop). Optional fields =
   extra checks (missing = skip with warning).
3. **Why version the contract.** If we later rename `steps`, an old agent would silently send the wrong shape.
   An explicit `contract_version` turns that into a loud, clear error ("agent speaks v1, platform speaks v2").

**Interview questions**
- Why does the platform talk to agents over HTTP instead of importing them as Python libraries?
- What is the difference between a missing required field and a missing optional field, and why treat them differently?
- Why gate on client-side latency rather than the latency the agent reports?
- Why should unknown keys in the config be errors instead of being ignored?
- Which HTTP errors should be retried, and which should not? Why?
