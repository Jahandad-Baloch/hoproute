"""Hybrid Graph + Vector retriever with weighted Reciprocal Rank Fusion and reranking.

Queries both `VectorRetriever` (Qdrant dense+SPLADE) and `GraphRetriever` (Neo4j 1-2 hop),
merges ranked chunk pools via weighted RRF while preserving provenance metadata, and
optionally applies cross-encoder reranking over the fused candidate set.

Key entry points: `HybridRetriever`, `fuse_rrf()`.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from hoproute.contracts.schemas import RetrievalMode, RetrievedChunk
from hoproute.retrieval.base import BaseRetriever
from hoproute.vector.encoders import RerankerProtocol


def fuse_rrf(
    vector_hits: list[RetrievedChunk],
    graph_hits: list[RetrievedChunk],
    rrf_k: int = 60,
    vector_weight: float = 1.0,
    graph_weight: float = 1.0,
) -> list[RetrievedChunk]:
    """Merge vector and graph rankings using weighted Reciprocal Rank Fusion."""
    scores: dict[str, float] = defaultdict(float)
    best_chunk: dict[str, RetrievedChunk] = {}
    entity_union: dict[str, set[str]] = defaultdict(set)
    prov: dict[str, dict[str, Any]] = defaultdict(dict)

    for rank, chunk in enumerate(vector_hits, start=1):
        scores[chunk.chunk_id] += vector_weight / (rrf_k + rank)
        best_chunk.setdefault(chunk.chunk_id, chunk)
        entity_union[chunk.chunk_id].update(chunk.entity_ids)
        prov[chunk.chunk_id]["vector_rank"] = rank
        prov[chunk.chunk_id]["vector_score"] = chunk.score

    for rank, chunk in enumerate(graph_hits, start=1):
        scores[chunk.chunk_id] += graph_weight / (rrf_k + rank)
        best_chunk.setdefault(chunk.chunk_id, chunk)
        entity_union[chunk.chunk_id].update(chunk.entity_ids)
        prov[chunk.chunk_id]["graph_rank"] = rank
        prov[chunk.chunk_id]["graph_score"] = chunk.score
        if "min_hop" in chunk.metadata:
            prov[chunk.chunk_id]["min_hop"] = chunk.metadata["min_hop"]

    ranked_ids = sorted(scores, key=lambda cid: scores[cid], reverse=True)
    fused: list[RetrievedChunk] = []
    for idx, cid in enumerate(ranked_ids, start=1):
        base = best_chunk[cid]
        merged_meta = dict(base.metadata)
        merged_meta.update(prov[cid])
        fused.append(
            base.model_copy(
                update={
                    "score": float(scores[cid]),
                    "retrieval_method": RetrievalMode.HYBRID,
                    "rank": idx,
                    "entity_ids": sorted(entity_union[cid]),
                    "metadata": merged_meta,
                }
            )
        )
    return fused


class HybridRetriever:
    """Combines Qdrant vector search, Neo4j graph traversal, RRF fusion, and reranking."""

    def __init__(
        self,
        vector_retriever: BaseRetriever,
        graph_retriever: BaseRetriever,
        reranker: RerankerProtocol | None = None,
        vector_fetch_k: int = 20,
        graph_fetch_k: int = 20,
        rerank_candidates: int = 15,
        rrf_k: int = 60,
        vector_weight: float = 1.0,
        graph_weight: float = 1.0,
    ) -> None:
        self.vector_retriever = vector_retriever
        self.graph_retriever = graph_retriever
        self.reranker = reranker
        self.vector_fetch_k = vector_fetch_k
        self.graph_fetch_k = graph_fetch_k
        self.rerank_candidates = rerank_candidates
        self.rrf_k = rrf_k
        self.vector_weight = vector_weight
        self.graph_weight = graph_weight

    @property
    def name(self) -> str:
        return f"{RetrievalMode.HYBRID}+rerank" if self.reranker else str(RetrievalMode.HYBRID)

    def retrieve(self, query: str, top_k: int = 10) -> list[RetrievedChunk]:
        v_hits = self.vector_retriever.retrieve(query, top_k=self.vector_fetch_k)
        g_hits = self.graph_retriever.retrieve(query, top_k=self.graph_fetch_k)
        fused = fuse_rrf(
            vector_hits=v_hits,
            graph_hits=g_hits,
            rrf_k=self.rrf_k,
            vector_weight=self.vector_weight,
            graph_weight=self.graph_weight,
        )

        if self.reranker is not None:
            pool = fused[: max(top_k, self.rerank_candidates)]
            return self.reranker.rerank(query=query, candidates=pool, top_k=top_k)
        return fused[:top_k]
