PYTHON := .venv/bin/python
PIP := .venv/bin/pip
PYTEST := .venv/bin/pytest
RUFF := .venv/bin/ruff

.PHONY: help venv install test test-file lint fix format example forecast-eval benchmark backtest storage-demo portfolio-demo fetch-entsoe clean-pyc

help:
	@echo "Available targets:"
	@echo "  make venv            Create local Python 3.11 virtualenv"
	@echo "  make install         Install requirements into .venv"
	@echo "  make test            Run pytest"
	@echo "  make test-file FILE=tests/test_simple_battery_simulator.py"
	@echo "  make lint            Run ruff check"
	@echo "  make fix             Run ruff check --fix"
	@echo "  make format          Run ruff format"
	@echo "  make example         Run optimization e2e example"
	@echo "  make forecast-eval   Run walk-forward forecast-only evaluation"
	@echo "  make benchmark       Run the canonical day-ahead benchmark (12 months, all models)"
	@echo "  make backtest        Run walk-forward forecast/PnL backtest"
	@echo "  make storage-demo    Run optimization with CSV storage/plots"
	@echo "  make portfolio-demo  Run multi-battery portfolio demo"
	@echo "  make fetch-entsoe    Fetch ENTSO-E data using ENTSOE_API_KEY"
	@echo "  make clean-pyc       Remove Python bytecode caches"

venv:
	python3.11 -m venv .venv


backtest-14-days:
	.venv/bin/python examples/run_walk_forward_backtest.py --backtest-days 14 --train-days 90

install: venv
	$(PIP) install -r requirements.txt

test:
	$(PYTEST)

test-file:
	$(PYTEST) $(FILE)

lint:
	$(RUFF) check .

fix:
	$(RUFF) check --fix .

format:
	$(RUFF) format .

example:
	$(PYTHON) examples/run_optimization_e2e.py

forecast-eval:
	$(PYTHON) examples/run_forecast_evaluation.py --evaluation-days 30 --train-days 90

benchmark:
	$(PYTHON) examples/run_benchmark.py

backtest:
	$(PYTHON) examples/run_walk_forward_backtest.py

storage-demo:
	MPLBACKEND=Agg MPLCONFIGDIR=/private/tmp/mpl $(PYTHON) examples/run_optimization_with_storage.py

portfolio-demo:
	MPLBACKEND=Agg MPLCONFIGDIR=/private/tmp/mpl $(PYTHON) examples/demo_complete_system.py

fetch-entsoe:
	$(PYTHON) examples/fetch_entsoe_raw_data.py

clean-pyc:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
