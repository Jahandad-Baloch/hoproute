"""VectorRetriever adapter implementing `BaseRetriever` over `QdrantVectorStore`.

Key entry points: `VectorRetriever`.
"""

from __future__ import annotations

from hoproute.contracts.schemas import RetrievalMode, RetrievedChunk
from hoproute.vector.qdrant_store import QdrantVectorStore


class VectorRetriever:
    """Wraps Qdrant dense/sparse/RRF hybrid search + optional reranking as a `BaseRetriever`."""

    def __init__(
        self,
        store: QdrantVectorStore,
        mode: RetrievalMode = RetrievalMode.VECTOR_HYBRID,
        prefetch_k: int = 30,
        rerank: bool = False,
        rerank_candidates: int = 15,
    ) -> None:
        self.store = store
        self.mode = mode
        self.prefetch_k = prefetch_k
        self.rerank = rerank
        self.rerank_candidates = rerank_candidates

    @property
    def name(self) -> str:
        return f"{self.mode}+rerank" if self.rerank else str(self.mode)

    def retrieve(self, query: str, top_k: int = 10) -> list[RetrievedChunk]:
        return self.store.search(
            query=query,
            top_k=top_k,
            mode=self.mode,
            prefetch_k=self.prefetch_k,
            rerank=self.rerank,
            rerank_candidates=self.rerank_candidates,
        )
