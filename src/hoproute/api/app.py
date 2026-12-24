# src/hoproute/api/app.py
"""FastAPI serving layer for HopRoute Adaptive Retrieval Platform.

Dynamically loads the `@champion` router and prompt from MLflow, routes incoming queries,
executes citation-verified synthesis, and emits correlated OpenInference spans to Phoenix.

Key entry points: `create_app()`, `app`.
"""

from __future__ import annotations

import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from hoproute.contracts.config import get_settings
from hoproute.contracts.schemas import QueryResponse, RetrievalMode
from hoproute.generation.llm_client import LLMClient, LLMRequestConfig
from hoproute.generation.synthesizer import GroundedGenerator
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
        self.retrievers: dict[RetrievalMode, BaseRetriever] = {}
        self.generator: GroundedGenerator | None = None
        self.settings: Any = None
        self.tracer: Any = None


state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    # Startup: Load backing connections, encoders, and champion router
    settings = get_settings()
    state.settings = settings
    state.tracer = get_tracer(
        endpoint=settings.phoenix_collector_endpoint, project=settings.phoenix_project_name
    )

    dense = DenseEncoder(
        settings.dense_model, cache_dir=settings.fastembed_cache_dir, threads=settings.onnx_threads
    )
    sparse = SparseEncoder(
        settings.sparse_model, cache_dir=settings.fastembed_cache_dir, threads=settings.onnx_threads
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
        uri=settings.neo4j_uri, user=settings.neo4j_user, password=settings.neo4j_password
    )

    vec_ret = VectorRetriever(vec_store, mode=RetrievalMode.VECTOR_HYBRID, rerank=False)
    graph_ret = GraphRetriever(graph_store, encoder=dense, max_hops=2)
    hybrid_ret = HybridRetriever(vec_ret, graph_ret, reranker=reranker, rerank_candidates=15)

    state.retrievers = {
        RetrievalMode.VECTOR_HYBRID: vec_ret,
        RetrievalMode.GRAPH: graph_ret,
        RetrievalMode.HYBRID: hybrid_ret,
    }

    # Load router from local checkpoint or fallback
    router_path = Path("models/router/champion_router.pkl")
    if router_path.exists():
        state.router = LearnedRouter.load(router_path)

    # Initialize synthesis generator
    llm_cfg = LLMRequestConfig(
        reasoning_effort=settings.llm_reasoning_effort,
        provider_sort=settings.llm_provider_sort,
        require_parameters=settings.llm_require_parameters,
        openrouter_cache=settings.openrouter_cache,
    )
    llm = LLMClient(
        model=settings.llm_model,
        api_key=settings.openrouter_api_key,
        api_base=settings.openrouter_base_url,
        cache_path=settings.llm_cache_path,
        config=llm_cfg,
    )
    state.generator = GroundedGenerator(llm=llm, max_context_chunks=8)
    yield


app = FastAPI(title="HopRoute API", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "healthy", "service": "hoproute-serving"}


@app.post("/query", response_model=QueryResponse)
def handle_query(req: QueryRequest) -> QueryResponse:
    t0 = time.perf_counter()
    query = req.query.strip()

    with state.tracer.span("hoproute.query", {"input.value": query}) as root_span:
        # 1. Routing step
        if req.force_mode is not None:
            chosen_mode = req.force_mode
            confidence = 1.0
        elif state.router is not None:
            chosen_mode, confidence = state.router.predict(query)
        else:
            chosen_mode = rule_based_router(query)
            confidence = 0.85

        root_span.set_attribute("hoproute.route_selected", str(chosen_mode))
        root_span.set_attribute("hoproute.router_confidence", confidence)

        # 2. Retrieval step
        retriever = state.retrievers.get(chosen_mode) or state.retrievers[RetrievalMode.HYBRID]
        with state.tracer.span(f"hoproute.retrieval.{chosen_mode}"):
            chunks = retriever.retrieve(query, top_k=8)

        # 3. Grounded Synthesis & Citation Check
        if state.generator is None:
            raise HTTPException(status_code=500, detail="Generator not initialized")

        with state.tracer.span("hoproute.synthesis"):
            out = state.generator.generate(query, chunks)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        root_span.set_attribute("output.value", out.answer)
        root_span.set_attribute("hoproute.citation_passed", out.citation_check.passed)
        root_span.set_attribute(
            "hoproute.citation_precision", out.citation_check.citation_precision
        )
        root_span.set_attribute("hoproute.latency_ms", latency_ms)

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
            phoenix_trace_id=trace_id,
            latency_ms=latency_ms,
        )
