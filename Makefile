.PHONY: help install up down ps logs data data-drift data-verify smoke drift-demo lint typecheck test test-regression test-integration test-all check clean

PYTHON ?= uv run python

help: ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-16s\033[0m %s\n", $$1, $$2}'

install: ## Create/sync virtual environment via uv
	uv sync --extra dev

up: ## Start Neo4j, Qdrant, MLflow, and Arize Phoenix and wait until healthy
	docker compose up -d --wait
	@echo "Neo4j:   http://localhost:$${NEO4J_HTTP_PORT:-7474}"
	@echo "Qdrant:  http://localhost:$${QDRANT_HTTP_PORT:-6333}/dashboard"
	@echo "MLflow:  http://localhost:$${MLFLOW_PORT:-5000}"
	@echo "Phoenix: http://localhost:$${PHOENIX_PORT:-6006}"

down: ## Stop all containers (preserve volumes)
	docker compose down

ps: ## Show service status
	docker compose ps

logs: ## Tail container logs
	docker compose logs -f --tail=100

data: ## Download and freeze 600/150/450 splits + shared corpus + SHA-256 manifest
	$(PYTHON) scripts/prepare_datasets.py --output-dir data/processed --sample-dir data/sample

data-drift: ## Also prepare 100-query OOD drift slice (AIR-Bench/qa_news_en)
	$(PYTHON) scripts/prepare_datasets.py --output-dir data/processed --sample-dir data/sample --with-drift

data-verify: ## Verify frozen data files against SHA-256 manifest
	$(PYTHON) scripts/prepare_datasets.py --output-dir data/processed --verify

smoke: ## Build deterministic offline sample fixture only (no large HF download)
	$(PYTHON) scripts/prepare_datasets.py --sample-dir data/sample --sample-only

drift-demo: ## Replay 50 OOD news queries into local FastAPI -> Arize Phoenix
	$(PYTHON) scripts/simulate_drift.py --count 50

lint: ## Run ruff linter and formatting check
	uv run ruff check src scripts tests
	uv run ruff format --check src scripts tests

typecheck: ## Run strict mypy type check
	uv run mypy src scripts

test: ## Run fast unit tests (excluding integration/Docker tests)
	uv run pytest -m "not integration" --cov=src/hoproute --cov-report=term-missing

test-regression: ## Run cached CI retrieval & contract regression gate (requires `make smoke`)
	uv run pytest -m "regression" -v

test-integration: ## Run Docker-backed serving & Phoenix tracing integration tests (requires `make up`)
	uv run pytest -m "integration" -v

test-all: ## Run all unit, regression, and integration tests (requires `make up`)
	uv run pytest -v

check: lint typecheck test ## Run full local CI quality gate

clean: ## Remove caches and temporary artifacts (keeps frozen data)
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage
	find . -type d -name "__pycache__" -exec rm -rf {} +
