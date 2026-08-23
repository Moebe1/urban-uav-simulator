.PHONY: test lint format run quick

test:
	python -m pytest

lint:
	python -m ruff check src tests

format:
	python -m ruff format src tests

run:
	python -m uavsim.cli run --config configs/prototype.yaml

quick:
	python -m uavsim.cli run --config configs/prototype.yaml --runs 10
