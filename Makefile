.PHONY: setup test lint format run quick dev build serve

setup:
	uv sync --extra dev
	npm --prefix frontend install

test:
	uv run python -m pytest
	npm --prefix frontend test -- --run
	npm --prefix frontend run typecheck

lint:
	uv run python -m ruff check uavsim server tests

format:
	uv run python -m ruff format uavsim server tests

run:
	uv run python -m uavsim.cli run --config prototype --seed 42

quick:
	uv run python -m uavsim.cli campaign --config prototype --runs 10 --workers 1 --seed 42 --ablation all --output outputs/quick

dev:
	@uv run uvicorn server.app:app --reload & api_pid=$$!; trap 'kill $$api_pid' EXIT INT TERM; npm --prefix frontend run dev

build:
	npm --prefix frontend run build

serve: build
	uv run uvicorn server.app:app --host 127.0.0.1 --port 8000
