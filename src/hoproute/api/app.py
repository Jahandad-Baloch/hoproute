"""FastAPI serving layer for HopRoute Adaptive Retrieval Platform.

Dynamically loads `hoproute-router@champion` from the MLflow Model Registry (capturing
`mlflow_run_id`), routes incoming queries, runs citation-verified synthesis, and exports
correlated OpenInference spans (`CHAIN` -> `RETRIEVER` -> `LLM`) to Arize Phoenix.

Key entry points: `app`, `handle_query()`, `health_check()`.
"""

from __future__ import annotations

import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn as mlflow_sklearn
from fastapi import FastAPI, HTTPException
from mlflow import MlflowClient
from opentelemetry import trace
from opentelemetry.trace import StatusCode
from pydantic import BaseModel, Field

from hoproute.contracts.config import get_settings
from hoproute.contracts.schemas import QueryResponse, RetrievalMode
from hoproute.generation.llm_client import LLMClient, LLMRequestConfig
from hoproute.generation.synthesizer import GROUNDED_SYSTEM, GroundedGenerator
from hoproute.graph.neo4j_store import Neo4jGraphStore
from hoproute.observability import get_tracer
from hoproute.retrieval import BaseRetriever, GraphRetriever, HybridRetriever, VectorRetriever
from hoproute.router import LearnedRouter, rule_based_router
from hoproute.vector import CrossEncoderReranker, DenseEncoder, QdrantVectorStore, SparseEncoder


class QueryRequest(BaseModel):
    query: str = Field(min_length=3, description="Question to answer over the knowledge base")
    force_mode: RetrievalMode | None = Field(
        default=None, description="Optional manual retrieval override"
    )


class AppState:
    def __init__(self) -> None:
        self.router: LearnedRouter | None = None
        self.mlflow_run_id: str | None = None
        self.router_version: str | None = None
        self.retrievers: dict[RetrievalMode, BaseRetriever] = {}
        self.generator: GroundedGenerator | None = None
        self.settings: Any = None
        self.tracer: Any = None


state = AppState()


def _load_champion_router(tracking_uri: str) -> tuple[LearnedRouter | None, str | None, str | None]:
    """Load `@champion` router and its `run_id` from MLflow, falling back to local pickle."""
    try:
        mlflow.set_tracking_uri(tracking_uri)
        client = MlflowClient(tracking_uri=tracking_uri)
        mv = client.get_model_version_by_alias("hoproute-router", "champion")
        sk_model = mlflow_sklearn.load_model("models:/hoproute-router@champion")  # type: ignore[no-untyped-call]
        return (
            LearnedRouter(sk_model, model_name="mlflow@champion"),
            str(mv.run_id),
            str(mv.version),
        )
    except Exception:
        router_path = Path("models/router/champion_router.pkl")
        if router_path.exists():
            return LearnedRouter.load(router_path), None, "local_pkl"
        return None, None, None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    settings = get_settings()
    state.settings = settings
    state.tracer = get_tracer(
        endpoint=settings.phoenix_collector_endpoint,
        project=settings.phoenix_project_name,
    )

    dense = DenseEncoder(
        settings.dense_model,
        cache_dir=settings.fastembed_cache_dir,
        threads=settings.onnx_threads,
    )
    sparse = SparseEncoder(
        settings.sparse_model,
        cache_dir=settings.fastembed_cache_dir,
        threads=settings.onnx_threads,
    )
    reranker = CrossEncoderReranker(
        settings.reranker_model,
        cache_dir=settings.fastembed_cache_dir,
        threads=settings.onnx_threads,
    )

    vec_store = QdrantVectorStore.from_url(
        url=settings.qdrant_url,
        collection_name=settings.qdrant_collection,
        dense_encoder=dense,
        sparse_encoder=sparse,
        reranker=reranker,
    )
    graph_store = Neo4jGraphStore.from_uri(
        uri=settings.neo4j_uri,
        user=settings.neo4j_user,
        password=settings.neo4j_password,
    )

    vec_ret = VectorRetriever(vec_store, mode=RetrievalMode.VECTOR_HYBRID, rerank=False)
    graph_ret = GraphRetriever(graph_store, encoder=dense, max_hops=2)
    hybrid_fast_ret = HybridRetriever(vec_ret, graph_ret, reranker=None)
    hybrid_ret = HybridRetriever(vec_ret, graph_ret, reranker=reranker, rerank_candidates=15)

    state.retrievers = {
        RetrievalMode.VECTOR_HYBRID: vec_ret,
        RetrievalMode.GRAPH: graph_ret,
        RetrievalMode.HYBRID_FAST: hybrid_fast_ret,
        RetrievalMode.HYBRID: hybrid_ret,
    }

    state.router, state.mlflow_run_id, state.router_version = _load_champion_router(
        settings.mlflow_tracking_uri
    )

    llm_cfg = LLMRequestConfig(
        reasoning_effort=settings.llm_reasoning_effort,
        provider_sort=settings.llm_provider_sort,
        require_parameters=settings.llm_require_parameters,
        zdr=settings.llm_zdr,
        openrouter_cache=settings.openrouter_cache,
        openrouter_cache_ttl=settings.openrouter_cache_ttl,
    )
    llm = LLMClient(
        model=settings.llm_model,
        api_key=settings.openrouter_api_key,
        api_base=settings.openrouter_base_url,
        cache_path=settings.llm_cache_path,
        timeout_s=settings.llm_timeout_s,
        config=llm_cfg,
    )
    state.generator = GroundedGenerator(llm=llm, max_context_chunks=10)
    try:
        yield
    finally:
        graph_store.close()


app = FastAPI(title="HopRoute API", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health_check() -> dict[str, str | None]:
    return {
        "status": "healthy",
        "service": "hoproute-serving",
        "router_version": state.router_version,
        "mlflow_run_id": state.mlflow_run_id,
    }


@app.post("/query", response_model=QueryResponse)
def handle_query(req: QueryRequest) -> QueryResponse:
    t0 = time.perf_counter()
    query = req.query.strip()

    # Enrich outer FastAPI HTTP root span (if active) so Phoenix Traces/Spans tables populate
    http_root = trace.get_current_span()
    if http_root.is_recording():
        http_root.set_status(StatusCode.OK)
        http_root.set_attribute("openinference.span.kind", "CHAIN")
        http_root.set_attribute("input.value", query)
        if state.mlflow_run_id:
            http_root.set_attribute("mlflow.run_id", state.mlflow_run_id)
        if state.router_version:
            http_root.set_attribute("mlflow.router_version", state.router_version)

    with state.tracer.span(
        "hoproute.query",
        {
            "input.value": query,
            "mlflow.run_id": state.mlflow_run_id,
            "mlflow.router_version": state.router_version,
        },
        span_kind="CHAIN",
    ) as root_span:
        with state.tracer.span(
            "hoproute.router",
            {"input.value": query},
            span_kind="GUARDRAIL",
        ) as router_span:
            if req.force_mode is not None:
                chosen_mode = req.force_mode
                confidence = 1.0
                router_source = "forced_override"
            elif state.router is not None:
                chosen_mode, confidence = state.router.predict(query)
                router_source = state.router.model_name
            else:
                chosen_mode = rule_based_router(query)
                confidence = 0.85
                router_source = "rule_fallback"
            router_span.set_attribute("output.value", str(chosen_mode))
            router_span.set_attribute("hoproute.router_confidence", confidence)
            router_span.set_attribute("hoproute.router_source", router_source)

        root_span.set_attribute("hoproute.route_selected", str(chosen_mode))
        root_span.set_attribute("hoproute.router_confidence", confidence)

        retriever = state.retrievers.get(chosen_mode) or state.retrievers[RetrievalMode.HYBRID]
        with state.tracer.span(
            f"hoproute.retrieval.{chosen_mode}",
            {"input.value": query},
            span_kind="RETRIEVER",
        ) as ret_span:
            chunks = retriever.retrieve(query, top_k=10)
            ret_span.set_attribute("hoproute.retrieved_count", len(chunks))
            ret_span.set_attribute(
                "output.value",
                ", ".join(f"{c.chunk_id} ({c.title})" for c in chunks[:5]),
            )
            for i, c in enumerate(chunks[:10]):
                ret_span.set_attribute(f"retrieval.documents.{i}.document.id", c.chunk_id)
                ret_span.set_attribute(f"retrieval.documents.{i}.document.score", c.score)
                ret_span.set_attribute(
                    f"retrieval.documents.{i}.document.content",
                    f"{c.title}: {c.text}",
                )

        if state.generator is None:
            raise HTTPException(status_code=500, detail="Generator not initialized")

        ctx_preview = "\n\n".join(f"[{c.chunk_id}] {c.title}: {c.text}" for c in chunks[:10])
        with state.tracer.span(
            "hoproute.synthesis",
            {"input.value": query},
            span_kind="LLM",
        ) as llm_span:
            out = state.generator.generate(query, chunks)
            llm_span.set_attribute("output.value", out.answer)
            llm_span.set_attribute("llm.model_name", out.model)
            llm_span.set_attribute("llm.token_count.prompt", out.prompt_tokens)
            llm_span.set_attribute("llm.token_count.completion", out.completion_tokens)
            llm_span.set_attribute(
                "llm.token_count.total", out.prompt_tokens + out.completion_tokens
            )
            llm_span.set_attribute("hoproute.llm_cached", out.cached)
            llm_span.set_attribute("hoproute.cost_usd", out.cost_usd)
            llm_span.set_attribute("llm.input_messages.0.message.role", "system")
            llm_span.set_attribute("llm.input_messages.0.message.content", GROUNDED_SYSTEM)
            llm_span.set_attribute("llm.input_messages.1.message.role", "user")
            llm_span.set_attribute(
                "llm.input_messages.1.message.content",
                f"{ctx_preview}\n\nQuestion: {query}",
            )
            llm_span.set_attribute("llm.output_messages.0.message.role", "assistant")
            llm_span.set_attribute("llm.output_messages.0.message.content", out.answer)

        with state.tracer.span(
            "hoproute.citation_check",
            {"input.value": out.answer},
            span_kind="GUARDRAIL",
        ) as cit_span:
            cit_span.set_attribute("hoproute.citation_passed", out.citation_check.passed)
            cit_span.set_attribute(
                "hoproute.citation_precision", out.citation_check.citation_precision
            )
            cit_span.set_attribute("output.value", str(out.citation_check.valid_chunk_ids))

        latency_ms = (time.perf_counter() - t0) * 1000.0
        root_span.set_attribute("output.value", out.answer)
        root_span.set_attribute("hoproute.abstained", out.abstained)
        root_span.set_attribute("hoproute.citation_passed", out.citation_check.passed)
        root_span.set_attribute(
            "hoproute.citation_precision", out.citation_check.citation_precision
        )
        root_span.set_attribute("hoproute.latency_ms", latency_ms)

        if http_root.is_recording():
            http_root.set_attribute("output.value", out.answer)
            http_root.set_attribute("hoproute.route_selected", str(chosen_mode))
            http_root.set_attribute("hoproute.citation_passed", out.citation_check.passed)

        trace_ctx = root_span.get_span_context()
        trace_id = format(trace_ctx.trace_id, "032x") if trace_ctx else None

        return QueryResponse(
            query=query,
            answer=out.answer,
            abstained=out.abstained,
            route_selected=chosen_mode,
            router_confidence=confidence,
            retrieved_chunks=chunks,
            citation_check=out.citation_check,
            mlflow_run_id=state.mlflow_run_id,
            phoenix_trace_id=trace_id,
            latency_ms=latency_ms,
        )
