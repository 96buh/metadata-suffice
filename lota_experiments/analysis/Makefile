.PHONY: reproduce tables figures check
export MPLCONFIGDIR := $(CURDIR)/build/mpl
export MPLBACKEND := Agg
export PYTHONHASHSEED := 0
export LC_ALL := C.UTF-8
export SOURCE_DATE_EPOCH := 1797206400

reproduce: figures
	cp templates/*.tex generated/
	cd generated && latexmk -norc -pdf -halt-on-error -interaction=nonstopmode overview.tex boundary.tex workflow.tex

tables:
	uv run --locked python tools/evidence.py
	uv run --locked python tools/activation.py

figures: tables
	uv run --locked python tools/plots.py

check:
	uv run --locked ruff check tools
	uv run --locked ruff format --check tools
	uv run --locked pyrefly check
	uv run --locked pytest -q tools
