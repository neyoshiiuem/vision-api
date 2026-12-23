PY ?= .venv/bin/python
PORT ?= 8000

.PHONY: venv install train lint format typecheck test check serve docker-build docker-run

venv:
	python3 -m venv .venv

install: ## Install runtime, training and dev dependencies into .venv
	$(PY) -m pip install -e ".[train,dev]"

train: ## Train the CNN (downloads Fashion-MNIST into data/)
	$(PY) training/train.py --epochs 15 --seed 42

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

format:
	$(PY) -m ruff check --fix .
	$(PY) -m ruff format .

typecheck:
	$(PY) -m mypy

test:
	$(PY) -m pytest

check: lint typecheck test

serve:
	$(PY) -m uvicorn vision_api.main:app --host 127.0.0.1 --port $(PORT)

docker-build:
	docker build -t vision-api:latest .

docker-run:
	docker run --rm -p $(PORT):8000 vision-api:latest
