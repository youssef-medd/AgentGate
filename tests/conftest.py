"""Shared test fixtures. Tests never touch the network beyond 127.0.0.1 and need no API keys."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import httpx
import pytest
import uvicorn
from fastapi import FastAPI

from tests.fixtures.mock_agent import create_app

FIXTURES = Path(__file__).parent / "fixtures"
EVALS_DIR = FIXTURES / "evals"


@contextmanager
def serve(app: FastAPI) -> Iterator[str]:
    """Run an ASGI app on a free local port in a background thread; yield its base URL."""
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        if time.monotonic() > deadline:
            raise RuntimeError("mock server did not start")
        time.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=5)


@pytest.fixture
def mock_server() -> Iterator[Callable[[str], str]]:
    """Start mock agents on demand: ``url = mock_server("good")``."""
    stack: list = []

    def start(mode: str = "good") -> str:
        cm = serve(create_app(mode))
        url = cm.__enter__()
        stack.append(cm)
        return url

    yield start
    for cm in reversed(stack):
        cm.__exit__(None, None, None)


@pytest.fixture
def asgi_transport() -> Callable[[str], httpx.ASGITransport]:
    """In-process transport to a mock agent (fast, no sockets)."""
    return lambda mode="good": httpx.ASGITransport(app=create_app(mode))
