"""Canonical Pydantic v2 domain schemas shared across all HopRoute pipeline stages.

Defines data contracts for normalized corpus/questions, grounded KG triples, unified
retrieval results, deterministic citation verification, and FastAPI responses.

Key entry points: `RetrievalMode`, `CorpusChunk`, `NormalizedQuestion`, `ExtractedTriple`,
`VerifiedTriple`, `RetrievedChunk`, `CitationCheckResult`, `QueryResponse`.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class RetrievalMode(StrEnum):
    VECTOR_DENSE = "vector_dense"
    VECTOR_SPARSE = "vector_sparse"
    VECTOR_HYBRID = "vector_hybrid"
    HYBRID_FAST = "hybrid_fast"
    GRAPH = "graph"
    HYBRID = "hybrid"


class CorpusChunk(BaseModel):
    """Canonical chunk stored identically across JSONL, Qdrant, and Neo4j."""

    chunk_id: str
    title: str
    text: str
    source_datasets: list[str] = Field(default_factory=list)


class NormalizedQuestion(BaseModel):
    """Canonical question format produced by `scripts/prepare_datasets.py`."""

    id: str
    dataset: str
    split: str
    question: str
    answer: str
    answer_aliases: list[str] = Field(default_factory=list)
    question_type: str
    hop_count: int = Field(ge=1)
    gold_chunk_ids: list[str]
    evidences: list[list[str]] = Field(default_factory=list)


class ExtractedTriple(BaseModel):
    """Raw LLM-extracted relationship candidate before deterministic grounding."""

    subject: str = Field(min_length=1)
    subject_type: str = Field(default="Entity")
    relation: str = Field(min_length=1)
    object: str = Field(min_length=1)
    object_type: str = Field(default="Entity")
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)


class VerifiedTriple(ExtractedTriple):
    """Triple that passed deterministic source-chunk grounding verification."""

    source_chunk_id: str
    subject_grounded: bool
    object_grounded: bool
    valid_from: str | None = None
    valid_to: str | None = None


class RetrievedChunk(BaseModel):
    """Unified retrieval result contract across Vector, Graph, Hybrid, and Reranker."""

    chunk_id: str
    title: str
    text: str
    score: float
    retrieval_method: str
    rank: int = Field(ge=1)
    entity_ids: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class CitationCheckResult(BaseModel):
    """Deterministic post-generation citation verification output."""

    cited_chunk_ids: list[str] = Field(default_factory=list)
    valid_chunk_ids: list[str] = Field(default_factory=list)
    invalid_chunk_ids: list[str] = Field(default_factory=list)
    citation_precision: float = Field(default=1.0, ge=0.0, le=1.0)
    passed: bool = True


class QueryResponse(BaseModel):
    """Public FastAPI `/query` response contract."""

    query: str
    answer: str
    abstained: bool = False
    route_selected: RetrievalMode
    router_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    citation_check: CitationCheckResult
    mlflow_run_id: str | None = None
    phoenix_trace_id: str | None = None
    latency_ms: float = Field(ge=0.0)
