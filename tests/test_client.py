import httpx
import pytest
import respx

from agentgate.client import AgentClient, AgentUnavailable
from agentgate.contract import ContractViolation
from tests.test_contract import FULL

URL = "http://agent.test/chat"


async def test_health_and_chat_against_mock(asgi_transport) -> None:
    async with AgentClient(URL, transport=asgi_transport("good")) as client:
        h = await client.health()
        assert h.agent == "mock"
        call = await client.chat("Do transfers above 50,000 need OTP?")
    assert call.error is None
    assert call.response is not None
    assert "OTP" in call.response.answer
    assert call.client_latency_ms is not None and call.client_latency_ms >= 0
    assert call.attempts == 1


async def test_missing_required_field_raises(asgi_transport) -> None:
    async with AgentClient(URL, transport=asgi_transport("missing_required")) as client:
        with pytest.raises(ContractViolation, match=r"metadata.steps"):
            await client.chat("hi")


async def test_wrong_version_health_raises(asgi_transport) -> None:
    async with AgentClient(URL, transport=asgi_transport("wrong_version")) as client:
        with pytest.raises(ContractViolation):
            await client.health()


async def test_500_is_retried_then_reported_as_error(asgi_transport) -> None:
    client = AgentClient(URL, retries=2, backoff_s=0, transport=asgi_transport("error500"))
    async with client:
        call = await client.chat("hi")
    assert call.response is None
    assert call.attempts == 3
    assert "HTTP 500" in (call.error or "")


@respx.mock
async def test_transient_failure_then_success() -> None:
    route = respx.post(URL).mock(
        side_effect=[
            httpx.ConnectError("down"),
            httpx.Response(503),
            httpx.Response(200, json=FULL),
        ]
    )
    async with AgentClient(URL, retries=2, backoff_s=0) as client:
        call = await client.chat("q")
    assert route.call_count == 3
    assert call.attempts == 3
    assert call.response is not None


@respx.mock
async def test_timeout_reported() -> None:
    respx.post(URL).mock(side_effect=httpx.ReadTimeout("slow"))
    async with AgentClient(URL, retries=1, backoff_s=0) as client:
        call = await client.chat("q")
    assert call.error == "failed after 2 attempts: timeout"


@respx.mock
async def test_4xx_is_not_retried() -> None:
    route = respx.post(URL).mock(return_value=httpx.Response(422, text="bad input"))
    async with AgentClient(URL, retries=3, backoff_s=0) as client:
        call = await client.chat("q")
    assert route.call_count == 1
    assert "HTTP 422" in (call.error or "")


@respx.mock
async def test_non_json_body_is_violation() -> None:
    respx.post(URL).mock(return_value=httpx.Response(200, text="<html>oops</html>"))
    async with AgentClient(URL) as client:
        with pytest.raises(ContractViolation, match="not valid JSON"):
            await client.chat("q")


@respx.mock
async def test_health_unreachable() -> None:
    respx.get("http://agent.test/health").mock(side_effect=httpx.ConnectError("refused"))
    async with AgentClient(URL) as client:
        with pytest.raises(AgentUnavailable):
            await client.health()


@respx.mock
async def test_custom_headers_are_sent() -> None:
    route = respx.post(URL).mock(return_value=httpx.Response(200, json=FULL))
    async with AgentClient(URL, headers={"X-AgentGate-Target": "canary"}) as client:
        await client.chat("q")
    assert route.calls[0].request.headers["X-AgentGate-Target"] == "canary"


class SleepRecorder:
    def __init__(self) -> None:
        self.calls: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)


@respx.mock
async def test_429_honours_retry_after() -> None:
    respx.post(URL).mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": "7"}),
            httpx.Response(429, headers={"Retry-After": "999"}),  # capped at 60
            httpx.Response(429),  # no header: exponential backoff (0.5 * 2**2)
            httpx.Response(200, json=FULL),
        ]
    )
    sleep = SleepRecorder()
    async with AgentClient(URL, retries=3, backoff_s=0.5, sleep=sleep) as client:
        call = await client.chat("q")
    assert call.response is not None and call.attempts == 4
    assert sleep.calls == [7.0, 60.0, 2.0]


@respx.mock
async def test_429_exhausted_says_rate_limited() -> None:
    respx.post(URL).mock(return_value=httpx.Response(429, headers={"Retry-After": "1"}))
    async with AgentClient(URL, retries=1, sleep=SleepRecorder()) as client:
        call = await client.chat("q")
    assert call.error == "failed after 2 attempts: HTTP 429 (rate limited)"


def test_retry_after_parsing() -> None:
    from agentgate.client import retry_after_seconds

    def r(value: str | None) -> float | None:
        headers = {"Retry-After": value} if value is not None else {}
        return retry_after_seconds(httpx.Response(429, headers=headers))

    assert r("3") == 3.0
    assert r("1.5") == 1.5
    assert r("-4") == 0.0
    assert r("Wed, 21 Oct 2026 07:28:00 GMT") is None
    assert r(None) is None
