"""Idempotent Qdrant hybrid vector store with dense, sparse, RRF fusion, and reranking.

Maps `chunk_id` deterministically to UUID5 point IDs, manages named `dense`/`sparse`
vectors with conditional BM25 IDF modifiers, and supports `chunk_id` payload filtering.

Key entry points: `QdrantVectorStore`, `chunk_id_to_point_id()`.
"""

from __future__ import annotations

import uuid
from typing import Any

from qdrant_client import QdrantClient, models

from hoproute.contracts.schemas import CorpusChunk, RetrievalMode, RetrievedChunk
from hoproute.vector.encoders import (
    DenseEncoderProtocol,
    RerankerProtocol,
    SparseEncoderProtocol,
)

_CHUNK_UUID_NAMESPACE = uuid.UUID("7f3b9a20-4c11-4f88-9e3d-1a92c0b74100")


def chunk_id_to_point_id(chunk_id: str) -> str:
    """Deterministic UUID5 so Qdrant upserts are strictly idempotent."""
    return str(uuid.uuid5(_CHUNK_UUID_NAMESPACE, chunk_id))


class QdrantVectorStore:
    """Hybrid dense + sparse + RRF vector store backed by Qdrant."""

    DENSE_VECTOR_NAME = "dense"
    SPARSE_VECTOR_NAME = "sparse"

    def __init__(
        self,
        client: QdrantClient,
        collection_name: str,
        dense_encoder: DenseEncoderProtocol,
        sparse_encoder: SparseEncoderProtocol,
        reranker: RerankerProtocol | None = None,
        enable_payload_indexes: bool = True,
    ) -> None:
        self.client = client
        self.collection_name = collection_name
        self.dense_encoder = dense_encoder
        self.sparse_encoder = sparse_encoder
        self.reranker = reranker
        self.enable_payload_indexes = enable_payload_indexes

    @classmethod
    def from_url(
        cls,
        url: str,
        collection_name: str,
        dense_encoder: DenseEncoderProtocol,
        sparse_encoder: SparseEncoderProtocol,
        reranker: RerankerProtocol | None = None,
        prefer_grpc: bool = False,
    ) -> QdrantVectorStore:
        client = QdrantClient(url=url, prefer_grpc=prefer_grpc, timeout=30)
        return cls(
            client=client,
            collection_name=collection_name,
            dense_encoder=dense_encoder,
            sparse_encoder=sparse_encoder,
            reranker=reranker,
        )

    def ensure_collection(self, recreate: bool = False) -> None:
        exists = self.client.collection_exists(self.collection_name)
        if exists and recreate:
            self.client.delete_collection(self.collection_name)
            exists = False

        if not exists:
            sparse_modifier = (
                models.Modifier.IDF
                if self.sparse_encoder.requires_idf_modifier
                else models.Modifier.NONE
            )
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    self.DENSE_VECTOR_NAME: models.VectorParams(
                        size=self.dense_encoder.dimension,
                        distance=models.Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    self.SPARSE_VECTOR_NAME: models.SparseVectorParams(
                        modifier=sparse_modifier,
                    )
                },
            )
            if self.enable_payload_indexes:
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name="chunk_id",
                    field_schema=models.PayloadSchemaType.KEYWORD,
                )

    def upsert_chunks(self, chunks: list[CorpusChunk], batch_size: int = 16) -> int:
        if not chunks:
            return 0
        self.ensure_collection(recreate=False)
        ordered = sorted(chunks, key=lambda c: len(c.title) + len(c.text))
        total = 0
        for start in range(0, len(ordered), batch_size):
            batch = ordered[start : start + batch_size]
            texts = [f"{c.title}\n{c.text}" for c in batch]
            dense_vecs = self.dense_encoder.embed_passages(texts, batch_size=batch_size)
            sparse_vecs = self.sparse_encoder.embed_passages(texts, batch_size=batch_size)

            points = [
                models.PointStruct(
                    id=chunk_id_to_point_id(chunk.chunk_id),
                    vector={
                        self.DENSE_VECTOR_NAME: dense,
                        self.SPARSE_VECTOR_NAME: models.SparseVector(
                            indices=sparse.indices,
                            values=sparse.values,
                        ),
                    },
                    payload={
                        "chunk_id": chunk.chunk_id,
                        "title": chunk.title,
                        "text": chunk.text,
                        "source_datasets": chunk.source_datasets,
                    },
                )
                for chunk, dense, sparse in zip(batch, dense_vecs, sparse_vecs, strict=True)
            ]
            self.client.upsert(collection_name=self.collection_name, points=points, wait=True)
            total += len(points)
        return total

    @staticmethod
    def _build_filter(chunk_id_filter: list[str] | None) -> models.Filter | None:
        if not chunk_id_filter:
            return None
        return models.Filter(
            must=[
                models.FieldCondition(
                    key="chunk_id",
                    match=models.MatchAny(any=chunk_id_filter),
                )
            ]
        )

    @staticmethod
    def _to_retrieved_chunks(points: list[models.ScoredPoint], method: str) -> list[RetrievedChunk]:
        results: list[RetrievedChunk] = []
        for idx, pt in enumerate(points, start=1):
            payload: dict[str, Any] = pt.payload or {}
            results.append(
                RetrievedChunk(
                    chunk_id=str(payload["chunk_id"]),
                    title=str(payload.get("title", "")),
                    text=str(payload.get("text", "")),
                    score=float(pt.score),
                    retrieval_method=method,
                    rank=idx,
                    metadata={"source_datasets": payload.get("source_datasets", [])},
                )
            )
        return results

    def search_dense(
        self,
        query: str,
        top_k: int = 10,
        chunk_id_filter: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        q_vec = self.dense_encoder.embed_query(query)
        resp = self.client.query_points(
            collection_name=self.collection_name,
            query=q_vec,
            using=self.DENSE_VECTOR_NAME,
            query_filter=self._build_filter(chunk_id_filter),
            limit=top_k,
            with_payload=True,
        )
        return self._to_retrieved_chunks(resp.points, RetrievalMode.VECTOR_DENSE)

    def search_sparse(
        self,
        query: str,
        top_k: int = 10,
        chunk_id_filter: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        q_sparse = self.sparse_encoder.embed_query(query)
        resp = self.client.query_points(
            collection_name=self.collection_name,
            query=models.SparseVector(indices=q_sparse.indices, values=q_sparse.values),
            using=self.SPARSE_VECTOR_NAME,
            query_filter=self._build_filter(chunk_id_filter),
            limit=top_k,
            with_payload=True,
        )
        return self._to_retrieved_chunks(resp.points, RetrievalMode.VECTOR_SPARSE)

    def search_hybrid_rrf(
        self,
        query: str,
        top_k: int = 10,
        prefetch_k: int = 30,
        chunk_id_filter: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        q_dense = self.dense_encoder.embed_query(query)
        q_sparse = self.sparse_encoder.embed_query(query)
        q_filter = self._build_filter(chunk_id_filter)

        resp = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=[
                models.Prefetch(
                    query=q_dense,
                    using=self.DENSE_VECTOR_NAME,
                    filter=q_filter,
                    limit=prefetch_k,
                ),
                models.Prefetch(
                    query=models.SparseVector(
                        indices=q_sparse.indices,
                        values=q_sparse.values,
                    ),
                    using=self.SPARSE_VECTOR_NAME,
                    filter=q_filter,
                    limit=prefetch_k,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=top_k,
            with_payload=True,
        )
        return self._to_retrieved_chunks(resp.points, RetrievalMode.VECTOR_HYBRID)

    def search(
        self,
        query: str,
        top_k: int = 10,
        mode: RetrievalMode = RetrievalMode.VECTOR_HYBRID,
        prefetch_k: int = 30,
        rerank: bool = False,
        rerank_candidates: int = 25,
        chunk_id_filter: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        fetch_k = max(top_k, rerank_candidates) if rerank else top_k

        if mode == RetrievalMode.VECTOR_DENSE:
            candidates = self.search_dense(query, top_k=fetch_k, chunk_id_filter=chunk_id_filter)
        elif mode == RetrievalMode.VECTOR_SPARSE:
            candidates = self.search_sparse(query, top_k=fetch_k, chunk_id_filter=chunk_id_filter)
        elif mode == RetrievalMode.VECTOR_HYBRID:
            candidates = self.search_hybrid_rrf(
                query,
                top_k=fetch_k,
                prefetch_k=max(prefetch_k, fetch_k),
                chunk_id_filter=chunk_id_filter,
            )
        else:
            raise ValueError(f"Unsupported vector search mode: {mode}")

        if rerank:
            if self.reranker is None:
                raise RuntimeError("rerank=True requested, but no CrossEncoderReranker configured.")
            return self.reranker.rerank(query=query, candidates=candidates, top_k=top_k)

        return candidates[:top_k]
