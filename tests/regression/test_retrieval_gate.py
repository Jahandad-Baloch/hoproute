"""Cached CI regression gate verifying retrieval recall, router features, and citation checks.

Executed by `.github/workflows/ci.yml` (`pytest -m regression`) after `make smoke`
using `QdrantClient(":memory:")` and deterministic test doubles.

Key entry points: `test_sample_fixture_hybrid_retrieval_regression_gate()`,
`test_router_and_citation_contract_regression_gate()`.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from hoproute.contracts.schemas import RetrievalMode
from hoproute.eval.ablation import load_chunks_jsonl, load_questions_jsonl
from hoproute.eval.metrics import evaluate_retrieval_batch
from hoproute.generation.citations import verify_citations
from hoproute.router.classifier import rule_based_router
from hoproute.router.features import FEATURE_NAMES, extract_query_features
from hoproute.vector.qdrant_store import QdrantVectorStore
from tests.unit.test_vector_and_contracts import (
    HashDenseEncoder,
    HashSparseEncoder,
    TokenOverlapReranker,
)


@pytest.mark.regression
def test_sample_fixture_hybrid_retrieval_regression_gate() -> None:
    sample_dir = Path("data/sample")
    corpus_path = sample_dir / "corpus.jsonl"
    questions_path = sample_dir / "questions.jsonl"
    if not corpus_path.exists() or not questions_path.exists():
        pytest.fail("Missing data/sample/ fixture; run `make smoke` before regression gate.")

    chunks = load_chunks_jsonl(corpus_path)
    questions = load_questions_jsonl(questions_path)
    store = QdrantVectorStore(
        client=QdrantClient(":memory:"),
        collection_name="regression_gate_chunks",
        dense_encoder=HashDenseEncoder(),
        sparse_encoder=HashSparseEncoder(),
        reranker=TokenOverlapReranker(),
        enable_payload_indexes=False,
    )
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


@pytest.mark.regression
def test_router_and_citation_contract_regression_gate() -> None:
    feats = extract_query_features("Do both Alice and Bob share the same birthplace in Canada?")
    assert len(feats) == len(FEATURE_NAMES)
    assert (
        rule_based_router("Do both Alice and Bob share the same birthplace in Canada?")
        == RetrievalMode.HYBRID
    )

    questions = load_questions_jsonl(Path("data/sample/questions.jsonl"))
    q = questions[0]
    chunks = load_chunks_jsonl(Path("data/sample/corpus.jsonl"))
    sample_hits = [
        {
            "chunk_id": c.chunk_id,
            "title": c.title,
            "text": c.text,
            "score": 1.0,
            "retrieval_method": "hybrid",
            "rank": i,
        }
        for i, c in enumerate(chunks, start=1)
    ]
    from hoproute.contracts.schemas import RetrievedChunk

    retrieved = [RetrievedChunk.model_validate(h) for h in sample_hits]
    cid = q.gold_chunk_ids[0]
    assert verify_citations(f"{q.answer} [{cid}]", retrieved).passed
    assert not verify_citations(f"{q.answer} [nonexistent_id]", retrieved).passed
