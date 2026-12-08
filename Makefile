# One entry point for humans and CI. Every target wraps `uv run` so the
# locked environment is used everywhere (no "works on my machine").

.PHONY: help setup lint format test

help:
	@echo "make setup   - install dependencies and git hooks"
	@echo "make lint    - ruff lint + format check"
	@echo "make format  - auto-fix lint issues and format code"
	@echo "make test    - run platform tests (no network, no API keys)"

setup:
	uv sync
	uv run pre-commit install

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

test:
	uv run pytest
