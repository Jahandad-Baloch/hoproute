"""Offline unit tests and CI regression gate for contracts, Qdrant hybrid retrieval, and IR eval.

Uses deterministic hash/overlap test doubles and `QdrantClient(":memory:")` so all
checks run without Docker containers, Hugging Face downloads, or paid LLM APIs.

Key entry points: `test_contracts_validation()`, `test_qdrant_idempotent_upsert_and_modes()`,
`test_ir_metrics_exact_calculations()`, `test_sample_fixture_hybrid_retrieval_regression_gate()`.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import pytest
from pydantic import ValidationError
from qdrant_client import QdrantClient

from hoproute.contracts import (
    CorpusChunk,
    ExtractedTriple,
    HopRouteSettings,
    NormalizedQuestion,
    RetrievalMode,
    RetrievedChunk,
)
from hoproute.eval.ablation import load_chunks_jsonl, load_questions_jsonl
from hoproute.eval.metrics import (
    evaluate_retrieval_batch,
    full_support_recall_at_k,
    mrr_at_k,
    ndcg_at_k,
    paired_bootstrap_ci,
    recall_at_k,
)
from hoproute.vector.encoders import SparseEmbeddingVector
from hoproute.vector.qdrant_store import QdrantVectorStore, chunk_id_to_point_id


# ---------------------------------------------------------------------------
# Deterministic offline test doubles (zero HF downloads in unit/CI tests)
# ---------------------------------------------------------------------------
class HashDenseEncoder:
    model_name = "test/hash-dense-64d"

    def __init__(self, dim: int = 64) -> None:
        self._dim = dim

    @property
    def dimension(self) -> int:
        return self._dim

    def _encode(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        tokens = [t.strip(".,?!:;()").lower() for t in text.split() if t.strip()]
        for tok in tokens:
            h = int(hashlib.sha256(tok.encode("utf-8")).hexdigest(), 16)
            vec[h % self._dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_passages(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._encode(query)


class HashSparseEncoder:
    model_name = "Qdrant/bm25"

    @property
    def requires_idf_modifier(self) -> bool:
        return True

    @staticmethod
    def _encode(text: str) -> SparseEmbeddingVector:
        counts: dict[int, float] = {}
        for tok in text.lower().split():
            clean = tok.strip(".,?!:;()")
            if len(clean) < 2:
                continue
            idx = int(hashlib.md5(clean.encode("utf-8")).hexdigest()[:8], 16)
            counts[idx] = counts.get(idx, 0.0) + 1.0
        items = sorted(counts.items())
        return SparseEmbeddingVector(
            indices=[k for k, _ in items],
            values=[v for _, v in items],
        )

    def embed_passages(self, texts: list[str], batch_size: int = 32) -> list[SparseEmbeddingVector]:
        return [self._encode(t) for t in texts]

    def embed_query(self, query: str) -> SparseEmbeddingVector:
        return self._encode(query)


class TokenOverlapReranker:
    model_name = "test/overlap-reranker"

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        q_tokens = {t.strip(".,?!").lower() for t in query.split() if len(t) > 2}
        rescored: list[RetrievedChunk] = []
        for c in candidates:
            d_tokens = {t.strip(".,?!").lower() for t in f"{c.title} {c.text}".split()}
            overlap = float(len(q_tokens & d_tokens)) / max(1, len(q_tokens))
            meta = dict(c.metadata)
            meta["pre_rerank_score"] = c.score
            meta["pre_rerank_rank"] = c.rank
            meta["reranker_model"] = self.model_name
            rescored.append(
                c.model_copy(
                    update={
                        "score": overlap,
                        "retrieval_method": f"{c.retrieval_method}+rerank",
                        "metadata": meta,
                    }
                )
            )
        rescored.sort(key=lambda c: c.score, reverse=True)
        limited = rescored[:top_k] if top_k is not None else rescored
        return [c.model_copy(update={"rank": i}) for i, c in enumerate(limited, start=1)]


def _build_memory_store(with_reranker: bool = True) -> QdrantVectorStore:
    return QdrantVectorStore(
        client=QdrantClient(":memory:"),
        collection_name="test_chunks",
        dense_encoder=HashDenseEncoder(),
        sparse_encoder=HashSparseEncoder(),
        reranker=TokenOverlapReranker() if with_reranker else None,
        enable_payload_indexes=False,
    )


# ---------------------------------------------------------------------------
# 1. Contract & Settings Tests
# ---------------------------------------------------------------------------
def test_contracts_validation() -> None:
    triple = ExtractedTriple(
        subject="Helios Robotics",
        relation="FOUNDED_IN",
        object="Waterloo",
        confidence=0.92,
    )
    assert triple.confidence == 0.92

    with pytest.raises(ValidationError):
        ExtractedTriple(subject="", relation="X", object="Y")

    with pytest.raises(ValidationError):
        ExtractedTriple(subject="A", relation="X", object="B", confidence=1.5)

    with pytest.raises(ValidationError):
        NormalizedQuestion(
            id="q1",
            dataset="sample",
            split="dev",
            question="Test?",
            answer="Yes",
            question_type="single",
            hop_count=0,
            gold_chunk_ids=[],
        )


def test_settings_env_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("QDRANT_URL", raising=False)
    monkeypatch.setenv("HOPROUTE_DENSE_MODEL", "Qwen/Qwen3-Embedding-0.6B-Q")
    monkeypatch.setenv("PHOENIX_GRPC_PORT", "14317")
    settings = HopRouteSettings()
    assert settings.dense_model == "Qwen/Qwen3-Embedding-0.6B-Q"
    assert settings.qdrant_url == "http://localhost:6333"


# ---------------------------------------------------------------------------
# 2. Qdrant :memory: Hybrid Retrieval & Reranking Tests
# ---------------------------------------------------------------------------
def test_qdrant_idempotent_upsert_and_modes() -> None:
    store = _build_memory_store(with_reranker=True)
    chunks = [
        CorpusChunk(
            chunk_id="c1",
            title="Vortex Logistics",
            text="Vortex Logistics is headquartered in Rotterdam and ships maritime freight.",
            source_datasets=["sample"],
        ),
        CorpusChunk(
            chunk_id="c2",
            title="Helios Robotics",
            text="Helios Robotics was founded in 2018 in Waterloo by Nadia Vance.",
            source_datasets=["sample"],
        ),
        CorpusChunk(
            chunk_id="c3",
            title="Apex Semiconductor",
            text="Apex Semiconductor supplies custom silicon wafers to Helios Robotics.",
            source_datasets=["sample"],
        ),
    ]

    assert chunk_id_to_point_id("c1") == chunk_id_to_point_id("c1")
    assert store.upsert_chunks(chunks) == 3
    # Re-upserting identical chunk_ids must not duplicate points
    assert store.upsert_chunks(chunks) == 3
    count_resp = store.client.count(collection_name=store.collection_name, exact=True)
    assert count_resp.count == 3

    for mode in (
        RetrievalMode.VECTOR_DENSE,
        RetrievalMode.VECTOR_SPARSE,
        RetrievalMode.VECTOR_HYBRID,
    ):
        hits = store.search(
            query="Where is Vortex Logistics headquartered in Rotterdam?",
            top_k=2,
            mode=mode,
            rerank=False,
        )
        assert len(hits) == 2
        assert hits[0].chunk_id == "c1"
        assert [h.rank for h in hits] == [1, 2]

    reranked = store.search(
        query="custom silicon wafers Helios Robotics",
        top_k=2,
        mode=RetrievalMode.VECTOR_HYBRID,
        rerank=True,
        rerank_candidates=3,
    )
    assert len(reranked) == 2
    assert reranked[0].chunk_id == "c3"
    assert reranked[0].retrieval_method == "vector_hybrid+rerank"
    assert "pre_rerank_score" in reranked[0].metadata


def test_qdrant_chunk_id_filter_and_error_guards() -> None:
    store = _build_memory_store(with_reranker=False)
    store.upsert_chunks(
        [
            CorpusChunk(chunk_id="c1", title="A", text="alpha bravo charlie"),
            CorpusChunk(chunk_id="c2", title="B", text="alpha delta echo"),
        ]
    )

    filtered = store.search(
        query="alpha bravo charlie",
        top_k=5,
        mode=RetrievalMode.VECTOR_HYBRID,
        chunk_id_filter=["c2"],
    )
    assert [h.chunk_id for h in filtered] == ["c2"]

    with pytest.raises(RuntimeError, match="no CrossEncoderReranker"):
        store.search(query="alpha", mode=RetrievalMode.VECTOR_HYBRID, rerank=True)

    with pytest.raises(ValueError, match="Unsupported vector search mode"):
        store.search(query="alpha", mode=RetrievalMode.GRAPH)


# ---------------------------------------------------------------------------
# 3. IR Metrics & Paired Bootstrap CI Tests
# ---------------------------------------------------------------------------
def test_ir_metrics_exact_calculations() -> None:
    # Gold: g1, g2; Retrieved: x, g1, g1 (dup), g2 -> deduped: [x, g1, g2]
    retrieved = ["x", "g1", "g1", "g2"]
    gold = ["g1", "g2"]

    assert recall_at_k(retrieved, gold, k=1) == 0.0
    assert recall_at_k(retrieved, gold, k=2) == pytest.approx(0.5)
    assert recall_at_k(retrieved, gold, k=3) == pytest.approx(1.0)

    # Full-support requires BOTH g1 and g2
    assert full_support_recall_at_k(retrieved, gold, k=2) == 0.0
    assert full_support_recall_at_k(retrieved, gold, k=3) == 1.0

    # First hit g1 is at rank 2
    assert mrr_at_k(retrieved, gold, k=3) == pytest.approx(0.5)

    # DCG at k=3: 0 + 1/log2(3) + 1/log2(4); IDCG at k=3: 1/log2(2) + 1/log2(3)
    expected_dcg = (1.0 / math.log2(3)) + (1.0 / math.log2(4))
    expected_idcg = (1.0 / math.log2(2)) + (1.0 / math.log2(3))
    assert ndcg_at_k(retrieved, gold, k=3) == pytest.approx(expected_dcg / expected_idcg)


def test_paired_bootstrap_ci_detects_lift() -> None:
    baseline = [0.0, 0.5, 0.0, 0.5, 0.0, 0.5, 0.0, 0.5]
    challenger = [1.0, 1.0, 1.0, 1.0, 0.5, 1.0, 1.0, 1.0]
    cmp = paired_bootstrap_ci(baseline, challenger, metric_name="recall@10", n_resamples=1000)

    assert cmp.mean_diff > 0.5
    assert cmp.ci_low > 0.0
    assert cmp.p_value < 0.05


# ---------------------------------------------------------------------------
# 4. CI Regression Gate (`pytest -m regression`)
# ---------------------------------------------------------------------------
@pytest.mark.regression
def test_sample_fixture_hybrid_retrieval_regression_gate() -> None:
    sample_dir = Path("data/sample")
    corpus_path = sample_dir / "corpus.jsonl"
    questions_path = sample_dir / "questions.jsonl"
    if not corpus_path.exists() or not questions_path.exists():
        pytest.fail("Missing data/sample/ fixture; run `make smoke` before regression gate.")

    chunks = load_chunks_jsonl(corpus_path)
    questions = load_questions_jsonl(questions_path)
    store = _build_memory_store(with_reranker=True)
    store.upsert_chunks(chunks)

    retrieved_map = {
        q.id: store.search(
            query=q.question,
            top_k=5,
            mode=RetrievalMode.VECTOR_HYBRID,
            rerank=True,
            rerank_candidates=len(chunks),
        )
        for q in questions
    }
    _, summary = evaluate_retrieval_batch(questions, retrieved_map, ks=(5,))
    overall = summary["overall"]

    assert overall["recall@5"] >= 0.80
    assert overall["full_support_recall@5"] >= 0.75
    assert overall["mrr@5"] >= 0.75
