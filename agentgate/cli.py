"""Command-line entry point: ``agentgate ...``.

Exit codes: 0 = ok, 1 = validation failed / gate failed, 2 = usage or setup error.
"""

from __future__ import annotations

import asyncio
from collections import Counter
from pathlib import Path

import typer
from rich.console import Console
from rich.progress import Progress

from agentgate import __version__
from agentgate.client import AgentClient, AgentUnavailable
from agentgate.config import ConfigError, EvalConfig, load_config
from agentgate.contract import ContractViolation, missing_optional_fields
from agentgate.dataset import DatasetError, load_dataset
from agentgate.report import print_run_summary
from agentgate.runner import Runner

app = typer.Typer(help="AgentGate: eval-gated CI/CD for LLM agents.", no_args_is_help=True)
# ASCII-only markers so output works on any terminal (including Windows cp1252 consoles).
console = Console(highlight=False)

OK = "[green][OK][/green]"
FAIL = "[red][FAIL][/red]"
WARN = "[yellow][WARN][/yellow]"

# Which checks lose their input when an optional metadata field is missing.
OPTIONAL_FIELD_IMPACT = {
    "retrieved_docs": "must_retrieve checks will be skipped",
    "retrieved_context": "faithfulness checks will be skipped",
    "cost_usd": "cost will be computed from tokens with litellm's price table",
    "models_used": "no checks affected",
    "trace_id": "no checks affected",
}


@app.callback()
def main() -> None:
    """AgentGate: eval-gated CI/CD for LLM agents."""


@app.command()
def version() -> None:
    """Print the AgentGate version."""
    typer.echo(__version__)


@app.command("validate-contract")
def validate_contract(
    endpoint: str = typer.Option(..., help="The agent's /chat URL."),
    health: str | None = typer.Option(None, help="The /health URL (default: derived)."),
    question: str = typer.Option("Hello, what can you help me with?", "--input"),
    timeout_s: float = typer.Option(30.0, "--timeout"),
) -> None:
    """Call /health and one /chat, and report any contract violations."""
    ok = asyncio.run(_validate_contract(endpoint, health, question, timeout_s))
    raise typer.Exit(0 if ok else 1)


async def _validate_contract(
    endpoint: str, health_url: str | None, question: str, timeout_s: float
) -> bool:
    async with AgentClient(endpoint, health_url, timeout_s=timeout_s, retries=0) as client:
        try:
            h = await client.health()
            console.print(f"{OK} GET {client.health_url}: agent={h.agent} version={h.version}")
        except (AgentUnavailable, ContractViolation) as e:
            console.print(f"{FAIL} {e}")
            return False

        try:
            call = await client.chat(question)
        except ContractViolation as e:
            console.print(f"{FAIL} {e}")
            return False
        if call.response is None:
            console.print(f"{FAIL} POST {endpoint}: {call.error}")
            return False

        meta = call.response.metadata
        console.print(
            f"{OK} POST {endpoint}: model={meta.model} steps={meta.steps} "
            f"tokens={meta.tokens.input}+{meta.tokens.output} "
            f"client_latency={call.client_latency_ms:.0f}ms"
        )
        for name in missing_optional_fields(call.response):
            console.print(f"{WARN} optional field '{name}' missing: {OPTIONAL_FIELD_IMPACT[name]}")
        console.print(f"{OK} contract v{meta.contract_version} satisfied")
        return True


@app.command("validate-dataset")
def validate_dataset(
    config: Path | None = typer.Option(None, help="config.yaml (validates it and its dataset)."),
    dataset: Path | None = typer.Option(None, help="golden.json on its own."),
) -> None:
    """Validate config.yaml and/or golden.json with friendly errors."""
    if config is None and dataset is None:
        console.print(f"{FAIL} pass --config or --dataset")
        raise typer.Exit(2)
    try:
        cfg = None
        if config is not None:
            cfg = load_config(config)
            console.print(f"{OK} config {config}: agent={cfg.agent} endpoint={cfg.endpoint}")
        dataset_path = dataset or cfg.dataset_path()  # type: ignore[union-attr]
        ds = load_dataset(dataset_path)
    except (ConfigError, DatasetError) as e:
        console.print(f"{FAIL} {e}")
        raise typer.Exit(1) from None

    types = Counter(chk.type for case in ds.cases for chk in case.checks)
    tags = Counter(tag for case in ds.cases for tag in case.tags)
    console.print(
        f"{OK} dataset {dataset_path}: {len(ds.cases)} cases, {sum(types.values())} checks"
    )
    console.print("     check types: " + ", ".join(f"{t}={n}" for t, n in sorted(types.items())))
    if tags:
        console.print("     tags: " + ", ".join(f"{t}={n}" for t, n in sorted(tags.items())))

    if cfg is not None and ds.uses_judge() and cfg.judge is None:
        console.print(f"{FAIL} dataset uses judge checks but config has no 'judge:' block")
        raise typer.Exit(1)


@app.command()
def run(
    config: Path = typer.Option(..., help="The agent's evals/config.yaml."),
    out: Path = typer.Option(Path("results.json"), help="Where to write results JSON."),
    runs: int | None = typer.Option(None, help="Override runs_per_case."),
    concurrency: int | None = typer.Option(None, help="Override concurrency."),
    endpoint: str | None = typer.Option(None, help="Override the /chat URL (e.g. a canary)."),
) -> None:
    """Run the golden set against the agent and write results.json.

    Exits 0 when the run completed (gating happens in `agentgate compare`),
    1 if the budget cap aborted it, 2 on config/contract/connection errors.
    """
    overrides = {
        k: v
        for k, v in {
            "runs_per_case": runs,
            "concurrency": concurrency,
            "endpoint": endpoint,
        }.items()
        if v is not None
    }
    try:
        cfg = load_config(config).with_overrides(**overrides)
        ds = load_dataset(cfg.dataset_path())
    except (ConfigError, DatasetError) as e:
        console.print(f"{FAIL} {e}")
        raise typer.Exit(2) from None

    total_runs = len(ds.cases) * cfg.runs_per_case
    console.print(
        f"Running {len(ds.cases)} cases x {cfg.runs_per_case} runs against {cfg.endpoint} "
        f"(concurrency {cfg.concurrency}, budget ${cfg.max_eval_cost_usd:.2f})"
    )
    try:
        with Progress(console=console, transient=True) as progress:
            task = progress.add_task("evaluating", total=total_runs)
            results = asyncio.run(
                Runner(
                    cfg, ds, judge=build_judge(cfg), on_run_done=lambda *_: progress.advance(task)
                ).run()
            )
    except (ConfigError, ContractViolation, AgentUnavailable) as e:
        console.print(f"{FAIL} {e}")
        raise typer.Exit(2) from None

    results.save(out)
    print_run_summary(results, console)
    console.print(f"Results written to {out}")
    raise typer.Exit(1 if results.aborted else 0)


def build_judge(cfg: EvalConfig) -> None:
    """LLM judge for faithfulness/llm_judge checks (added in Phase 3)."""
    return None
