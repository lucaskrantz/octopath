.PHONY: install doctor lint typecheck test check

install:
	uv sync --locked --extra ml --extra evaluation

doctor:
	uv run --no-sync octopus doctor

lint:
	uv run --no-sync ruff check src tests
	uv run --no-sync ruff format --check src tests

typecheck:
	uv run --no-sync pyright

test:
	uv run --no-sync pytest -m 'not real'

check: lint typecheck test
