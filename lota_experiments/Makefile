.PHONY: reproduce check

reproduce:
	$(MAKE) -C analysis reproduce
	cd analysis && PYTHONPATH=../src uv run --locked python ../results/grouping/replay.py

check:
	uv run --locked ruff check .
	uv run --locked ruff format --check .
	uv run --locked pyrefly check
	uv run --locked pytest -q
	$(MAKE) -C analysis check
