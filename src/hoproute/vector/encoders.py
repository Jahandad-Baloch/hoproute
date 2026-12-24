"""FastEmbed ONNX wrappers and structural `Protocol`s for dense, sparse, and reranker models.

Separates `passage_embed` and `query_embed` paths for asymmetric dense encoders, tracks
IDF requirements for sparse models (`Qdrant/bm25` vs. SPLADE/miniCOIL), and wraps cross-encoders.

Key entry points: `DenseEncoder`, `SparseEncoder`, `CrossEncoderReranker`,
`DenseEncoderProtocol`, `SparseEncoderProtocol`, `RerankerProtocol`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

from fastembed import SparseTextEmbedding, TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder

from hoproute.contracts.schemas import RetrievedChunk


@dataclass(frozen=True, slots=True)
class SparseEmbeddingVector:
    indices: list[int]
    values: list[float]


class DenseEncoderProtocol(Protocol):
    @property
    def model_name(self) -> str: ...

    @property
    def dimension(self) -> int: ...

    def embed_passages(self, texts: list[str], batch_size: int = 32) -> list[list[float]]: ...

    def embed_query(self, query: str) -> list[float]: ...


class SparseEncoderProtocol(Protocol):
    @property
    def model_name(self) -> str: ...

    @property
    def requires_idf_modifier(self) -> bool: ...

    def embed_passages(
        self, texts: list[str], batch_size: int = 32
    ) -> list[SparseEmbeddingVector]: ...

    def embed_query(self, query: str) -> SparseEmbeddingVector: ...


class RerankerProtocol(Protocol):
    @property
    def model_name(self) -> str: ...

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int | None = None,
    ) -> list[RetrievedChunk]: ...


_QWEN3_QUERY_INSTRUCTION = (
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
)


class DenseEncoder:
    def __init__(
        self,
        model_name: str,
        threads: int = 2,
        cache_dir: str | Path | None = None,
        enable_cpu_mem_arena: bool = False,
        query_instruction: str | None = None,
    ) -> None:
        self.model_name: str = model_name
        if query_instruction is not None:
            self.query_instruction = query_instruction
        elif "qwen3-embedding" in model_name.lower():
            self.query_instruction = _QWEN3_QUERY_INSTRUCTION
        else:
            self.query_instruction = ""

        self._model = TextEmbedding(
            model_name=model_name,
            threads=threads,
            cache_dir=str(cache_dir) if cache_dir else None,
            enable_cpu_mem_arena=enable_cpu_mem_arena,
        )
        self._dim: int | None = None

    @property
    def dimension(self) -> int:
        if self._dim is None:
            probe = next(iter(self._model.query_embed("dimension probe")))
            self._dim = len(probe)
        return self._dim

    def embed_passages(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        if not texts:
            return []
        vecs = self._model.passage_embed(texts, batch_size=batch_size)
        return [cast(list[float], v.tolist()) for v in vecs]

    def embed_query(self, query: str) -> list[float]:
        formatted = f"{self.query_instruction}{query}" if self.query_instruction else query
        vec = next(iter(self._model.query_embed(formatted)))
        return cast(list[float], vec.tolist())


class SparseEncoder:
    """FastEmbed ONNX sparse encoder (Qdrant/bm25, SPLADE, or miniCOIL)."""

    def __init__(
        self,
        model_name: str = "Qdrant/bm25",
        cache_dir: str | Path | None = None,
        threads: int = 2,
    ) -> None:
        self.model_name: str = model_name
        self._model = SparseTextEmbedding(
            model_name=model_name,
            cache_dir=str(cache_dir) if cache_dir else None,
            threads=threads,
        )

    @property
    def requires_idf_modifier(self) -> bool:
        """Qdrant/bm25 relies on server-side IDF; SPLADE/miniCOIL bake weights in."""
        return self.model_name.lower() == "qdrant/bm25"

    def embed_passages(self, texts: list[str], batch_size: int = 32) -> list[SparseEmbeddingVector]:
        if not texts:
            return []
        vecs = self._model.passage_embed(texts, batch_size=batch_size)
        return [
            SparseEmbeddingVector(
                indices=[int(i) for i in v.indices.tolist()],
                values=[float(val) for val in v.values.tolist()],
            )
            for v in vecs
        ]

    def embed_query(self, query: str) -> SparseEmbeddingVector:
        v = next(iter(self._model.query_embed(query)))
        return SparseEmbeddingVector(
            indices=[int(i) for i in v.indices.tolist()],
            values=[float(val) for val in v.values.tolist()],
        )


class CrossEncoderReranker:
    """FastEmbed ONNX cross-encoder reranker (`BAAI/bge-reranker-v2-m3` / `-int8`)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3-int8",
        cache_dir: str | Path | None = None,
        threads: int = 2,
    ) -> None:
        self.model_name: str = model_name
        self._model = TextCrossEncoder(
            model_name=model_name,
            cache_dir=str(cache_dir) if cache_dir else None,
            threads=threads,
        )

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []

        docs = [f"{c.title}\n{c.text}" if c.title else c.text for c in candidates]
        scores = [float(s) for s in self._model.rerank(query, docs)]

        rescored: list[RetrievedChunk] = []
        for chunk, new_score in zip(candidates, scores, strict=True):
            updated_meta = dict(chunk.metadata)
            updated_meta["pre_rerank_score"] = chunk.score
            updated_meta["pre_rerank_rank"] = chunk.rank
            updated_meta["reranker_model"] = self.model_name
            rescored.append(
                chunk.model_copy(
                    update={
                        "score": new_score,
                        "retrieval_method": f"{chunk.retrieval_method}+rerank",
                        "metadata": updated_meta,
                    }
                )
            )

        rescored.sort(key=lambda c: c.score, reverse=True)
        limited = rescored[:top_k] if top_k is not None else rescored
        return [c.model_copy(update={"rank": idx}) for idx, c in enumerate(limited, start=1)]
