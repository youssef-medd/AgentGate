import pytest

from agentgate.client import AgentClient
from agentgate.config import ConfigError, load_config
from agentgate.contract import ContractViolation
from agentgate.dataset import load_dataset, parse_dataset
from agentgate.runner import Runner
from tests.conftest import EVALS_DIR

CONFIG = load_config(EVALS_DIR / "config.yaml")
DATASET = load_dataset(EVALS_DIR / "golden.json")
URL = "http://mock/chat"


def make_runner(transport, config=CONFIG, dataset=DATASET, **kwargs) -> Runner:
    client = AgentClient(URL, transport=transport, retries=1, backoff_s=0)
    return Runner(config, dataset, client=client, **kwargs)


async def test_good_agent_passes_everything(asgi_transport) -> None:
    done = []
    results = await make_runner(
        asgi_transport("good"), on_run_done=lambda c, r: done.append(r)
    ).run()
    s = results.summary
    assert len(done) == 9
    assert s.cases_passed == 3 and s.pass_rate == 1.0
    assert s.pass_rate_ci95[0] == pytest.approx(0.4385, abs=1e-3)  # only 3 cases: wide CI
    assert s.flaky_cases == [] and s.failed_cases == []
    assert s.meets_min_pass_rate
    assert s.runs_total == 9 and s.runs_errored == 0
    assert results.models_seen == ["mock-large", "mock-small"]
    assert results.agent_version == "test"
    assert s.total_tokens == 3 * (438 + 990 + 132)
    assert s.latency_p95_ms is not None
    assert [r.run_index for r in results.cases[0].runs] == [0, 1, 2]


async def test_flaky_agent_detected() -> None:
    import httpx

    from tests.fixtures.mock_agent import create_app

    one_case = parse_dataset(
        {
            "version": 1,
            "cases": [
                DATASET.cases[0].model_dump(mode="json")
                | {"checks": [{"type": "answer_contains", "value": "OTP"}]}
            ],
        }
    )
    cfg = CONFIG.with_overrides(concurrency=1)  # deterministic order: calls 0, 1 pass; call 2 fails
    runner = make_runner(httpx.ASGITransport(app=create_app("flaky")), config=cfg, dataset=one_case)
    results = await runner.run()
    case = results.cases[0]
    assert (case.runs_passed, case.runs_completed) == (2, 3)
    assert case.flaky
    assert case.passed  # 2/3 >= 0.66
    assert results.summary.flaky_cases == ["transfers-otp-001"]
    assert "'OTP' not in answer" in case.failure_reasons[0]


async def test_stricter_threshold_fails_flaky_case(asgi_transport) -> None:
    import httpx

    from tests.fixtures.mock_agent import create_app

    cfg = CONFIG.with_overrides(concurrency=1, case_pass_threshold=1.0)
    one_case = parse_dataset({"version": 1, "cases": [DATASET.cases[0].model_dump(mode="json")]})
    results = await make_runner(
        httpx.ASGITransport(app=create_app("flaky")), config=cfg, dataset=one_case
    ).run()
    assert not results.cases[0].passed
    assert not results.summary.meets_min_pass_rate


async def test_agent_errors_count_as_failures(asgi_transport) -> None:
    results = await make_runner(asgi_transport("error500")).run()
    assert results.summary.runs_errored == 9
    assert results.summary.pass_rate == 0.0
    assert results.cases[0].failure_reasons[0].startswith("agent error: failed after 2 attempts")


async def test_contract_violation_stops_the_run(asgi_transport) -> None:
    with pytest.raises(ContractViolation):
        await make_runner(asgi_transport("missing_required")).run()


async def test_minimal_agent_skips_checks_and_warns(asgi_transport) -> None:
    results = await make_runner(asgi_transport("minimal")).run()
    otp_case = results.cases[0]
    statuses = {c.check.split("(")[0]: c.status for c in otp_case.runs[0].checks}
    assert statuses["must_retrieve"] == "skipped"
    assert otp_case.passed  # skipped checks do not fail a case
    assert any("retrieved_docs" in w for w in results.warnings)
    # mock models have no price, so cost is unknown and max_cost_usd is skipped
    oos = results.cases[2].runs[0]
    assert oos.cost_source == "unknown"
    assert {c.status for c in oos.checks if c.check.startswith("max_cost")} == {"skipped"}


async def test_cost_computed_from_price_table_when_agent_sends_none(
    asgi_transport, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("agentgate.pricing.price_from_table", lambda model, i, o: 0.002)
    results = await make_runner(asgi_transport("minimal")).run()
    run = results.cases[0].runs[0]
    assert run.cost_source == "price_table"
    assert run.cost_usd == 0.002
    assert results.summary.total_cost_usd == pytest.approx(9 * 0.002)


async def test_request_budget_aborts_remaining_runs(asgi_transport) -> None:
    cfg = CONFIG.with_overrides(concurrency=1, max_requests=4)
    results = await make_runner(asgi_transport("good"), config=cfg).run()
    s = results.summary
    assert results.aborted
    assert "max_requests=4" in (results.abort_reason or "")
    assert s.agent_requests == 4
    assert s.runs_skipped == 5
    assert not s.meets_min_pass_rate


async def test_retries_count_against_the_budget(asgi_transport) -> None:
    # error500 + retries=1 -> every run costs 2 requests
    cfg = CONFIG.with_overrides(concurrency=1, max_requests=4)
    results = await make_runner(asgi_transport("error500"), config=cfg).run()
    assert results.summary.agent_requests == 4
    assert results.summary.runs_skipped == 7


async def test_rate_limit_paces_chat_calls(asgi_transport) -> None:
    cfg = CONFIG.with_overrides(rate_limit_rpm=60)
    runner = make_runner(asgi_transport("good"), config=cfg)
    waits: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        waits.append(seconds)

    runner.rate_limiter._sleep = fake_sleep  # don't really wait 8 seconds in a test
    await runner.run()
    assert len(waits) == 8  # first call starts immediately, the other 8 wait for a slot
    assert max(waits) == pytest.approx(8.0, abs=0.5)  # 9th call: 8 slots x 1 s later


async def test_judge_checks_require_a_judge(asgi_transport) -> None:
    ds = parse_dataset(
        {
            "version": 1,
            "cases": [{"id": "x", "input": "q", "checks": [{"type": "faithfulness", "min": 0.5}]}],
        }
    )
    with pytest.raises(ConfigError, match="no judge is configured"):
        make_runner(asgi_transport("good"), dataset=ds)
