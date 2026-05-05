PYTHON ?= python

.PHONY: help setup install data train metrics evaluate predict app test sanity compile clean pipeline

help:
	@echo "Available targets:"
	@echo "  setup    - create virtual environment and install requirements (manual activation required)"
	@echo "  install  - install requirements"
	@echo "  data     - build processed train/test datasets"
	@echo "  train    - train and benchmark models"
	@echo "  metrics  - generate portfolio diagnostics"
	@echo "  evaluate - generate stakeholder/explainability artifacts"
	@echo "  predict  - generate submission file"
	@echo "  app      - run Streamlit app"
	@echo "  compile  - compile Python files"
	@echo "  sanity   - run pre-deploy sanity checks"
	@echo "  test     - run pytest suite"
	@echo "  clean    - remove local caches"
	@echo "  pipeline - run data + train + evaluate"

setup:
	$(PYTHON) -m venv .venv
	@echo "Activate venv then run: pip install -r requirements.txt"

install:
	pip install -r requirements.txt

data:
	$(PYTHON) -m src.make_dataset

train:
	$(PYTHON) -m src.train

metrics:
	$(PYTHON) -m src.portfolio_metrics

evaluate:
	$(PYTHON) -m src.evaluate

predict:
	$(PYTHON) -m src.predict --out submission.csv

app:
	streamlit run streamlit_app.py

sanity:
	$(PYTHON) -m src.sanity_check

compile:
	$(PYTHON) -m compileall .

test:
	pytest -q

clean:
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -prune -exec rm -rf {} +
	find . -type d -name ".mypy_cache" -prune -exec rm -rf {} +
	find . -type d -name ".ruff_cache" -prune -exec rm -rf {} +
	find . -type d -name ".ipynb_checkpoints" -prune -exec rm -rf {} +
	find . -type f \( -name "*.log" -o -name "*.tmp" -o -name "*.bak" \) -delete

pipeline: data train metrics evaluate
