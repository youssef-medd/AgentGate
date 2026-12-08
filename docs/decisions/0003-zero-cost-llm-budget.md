# ADR 0003: A $0 stack: free-tier LLMs, request budgets and rate limits

**Status:** accepted (replaces the dollar budget `max_eval_cost_usd` from the first version)

## Context

The project must cost $0 and must never be able to bill anyone. Paid LLM APIs are out. Free tiers exist
(Groq, Gemini API) and require no credit card: when you exceed a limit you get HTTP **429 Too Many Requests**,
not a bill. Their limits are counted in **requests per minute (RPM)** and **requests per day (RPD)**, usually
**per model** (in December 2026 Groq lists e.g. 30 RPM / 1,000 RPD for `openai/gpt-oss-20b`). Ollama runs
models locally with no limits at all. With these constraints, money is no longer the scarce resource; requests are.

## Decision

- **LLM providers:** Groq free tier by default, Gemini API free tier as fallback, Ollama for local dev. Model
  names live only in `.env` / `config.yaml` (litellm format, e.g. `groq/openai/gpt-oss-20b`); switching
  provider is a config change, not a code change.
- **The judge uses a different model than the agents**, so judge calls don't eat the agents' per-model quota.
  Defaults (from Groq's Limits page): `gpt-oss-20b` small, `gpt-oss-120b` large, `qwen3.8-27b` judge.
- **`max_requests` replaces `max_eval_cost_usd`.** The runner counts requests that hit the quota: every `/chat`
  attempt (retries included) plus every real judge call (cache hits are free). When the budget is used up,
  remaining runs are skipped and the run is marked `aborted`.
- **`rate_limit_rpm`** (agent) and **`judge.rate_limit_rpm`** pace calls client-side by spacing them evenly
  (`60 / rpm` seconds apart), so we stay under the limit instead of collecting 429s. `null` disables pacing
  (local Ollama, the mock agent).
- **429 handling:** the HTTP client retries 429 / 5xx with exponential backoff, and when the server sends a
  `Retry-After` header it waits exactly that long (capped at 60 s).
- **Cost is still computed and gated**, as *list-price cost* (what the run would cost on a paid plan), because a
  change that triples token usage is a real production regression even when our bill is $0.

## Consequences

- No step can create a bill. The worst case is a 429 and a slower or aborted run.
- Live evals are slower (pacing) and golden sets must stay small (25-30 cases), with `runs_per_case: 2` in PRs and
  3 nightly. Replay mode and the judge cache (Phase 7) keep most CI runs free of LLM calls entirely.
- `rate_limit_rpm` limits `/chat` requests, but one `/chat` may make several LLM calls inside the agent (classify,
  answer, validate). Agents must therefore also retry 429s themselves (litellm `num_retries`), and the config
  value should be set to roughly `provider RPM / LLM calls per chat`.
- Free-tier prompts may be used by providers to improve their products: only fictional data goes into this project.
- Production alternative: a paid tier with a dollar budget alert plus a token-bucket limiter shared across workers.
