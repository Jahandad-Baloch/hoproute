"""Typed runtime settings loaded from environment variables and `.env`.

Centralizes connection URIs and model pins for Neo4j, Qdrant, MLflow, Arize Phoenix,
FastEmbed ONNX encoders/rerankers, and LiteLLM with prompt caching.

Key entry points: `HopRouteSettings`, `get_settings()`.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class HopRouteSettings(BaseSettings):
    """Typed application settings loaded from environment / `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Neo4j
    neo4j_uri: str = Field(default="bolt://localhost:7687", alias="NEO4J_URI")
    neo4j_user: str = Field(default="neo4j", alias="NEO4J_USER")
    neo4j_password: str = Field(default="hoproute_dev_pw", alias="NEO4J_PASSWORD")

    # Qdrant
    qdrant_url: str = Field(default="http://localhost:6333", alias="QDRANT_URL")
    qdrant_collection: str = Field(default="hoproute_chunks", alias="QDRANT_COLLECTION_A")

    # Arize Phoenix
    phoenix_collector_endpoint: str = Field(
        default="http://localhost:6006/v1/traces",
        alias="PHOENIX_COLLECTOR_ENDPOINT",
    )
    phoenix_project_name: str = Field(default="hoproute", alias="PHOENIX_PROJECT_NAME")

    # MLflow
    mlflow_tracking_uri: str = Field(
        default="http://localhost:5000",
        alias="MLFLOW_TRACKING_URI",
    )
    mlflow_experiment_name: str = Field(
        default="hoproute-ablations",
        alias="MLFLOW_EXPERIMENT_NAME",
    )

    # FastEmbed ONNX models
    dense_model: str = Field(
        default="ibm-granite/granite-embedding-small-english-r2",
        alias="HOPROUTE_DENSE_MODEL",
    )
    sparse_model: str = Field(
        default="Qdrant/bm25",
        alias="HOPROUTE_SPARSE_MODEL",
    )
    qdrant_collection_b: str = Field(default="hoproute_chunks_qwen3", alias="QDRANT_COLLECTION_B")
    dense_model_b: str = Field(
        default="Qwen/Qwen3-Embedding-0.6B-Q", alias="HOPROUTE_DENSE_MODEL_B"
    )
    sparse_model_b: str = Field(
        default="prithivida/Splade_PP_en_v1", alias="HOPROUTE_SPARSE_MODEL_B"
    )

    reranker_model: str = Field(
        default="BAAI/bge-reranker-v2-m3-int8",
        alias="HOPROUTE_RERANKER_MODEL",
    )
    onnx_threads: int = Field(default=4, ge=1, alias="HOPROUTE_ONNX_THREADS")

    fastembed_cache_dir: Path = Field(
        default=Path(".cache/fastembed"),
        alias="HOPROUTE_FASTEMBED_CACHE_DIR",
    )

    # LLM (OpenRouter via OpenAI SDK) & deterministic cache
    llm_model: str = Field(
        default="nvidia/nemotron-3.5-lightning",
        alias="HOPROUTE_LLM_MODEL",
    )
    llm_fallback_models: str = Field(
        default="google/gemma-4-26b-a4b-it,deepseek/deepseek-v4.1-flash-1214",
        alias="HOPROUTE_LLM_FALLBACK_MODELS",
    )
    openrouter_api_key: str = Field(default="", alias="OPENROUTER_API_KEY")
    openrouter_base_url: str = Field(
        default="https://openrouter.ai/api/v1", alias="OPENROUTER_BASE_URL"
    )
    llm_cache_path: Path = Field(
        default=Path(".cache/litellm_cache.sqlite"),
        alias="HOPROUTE_LLM_CACHE_PATH",
    )
    llm_reasoning_effort: str = Field(default="none", alias="HOPROUTE_LLM_REASONING_EFFORT")
    llm_provider_sort: str = Field(default="latency", alias="HOPROUTE_LLM_PROVIDER_SORT")
    llm_require_parameters: bool = Field(default=True, alias="HOPROUTE_LLM_REQUIRE_PARAMETERS")
    llm_zdr: bool = Field(default=False, alias="HOPROUTE_LLM_ZDR")
    openrouter_cache: bool = Field(default=True, alias="HOPROUTE_OPENROUTER_CACHE")
    openrouter_cache_ttl: int = Field(
        default=3600, ge=1, le=86400, alias="HOPROUTE_OPENROUTER_CACHE_TTL"
    )
    llm_timeout_s: float = Field(default=60.0, gt=0.0, alias="HOPROUTE_LLM_TIMEOUT_S")


@lru_cache(maxsize=1)
def get_settings() -> HopRouteSettings:
    return HopRouteSettings()
