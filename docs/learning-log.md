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
