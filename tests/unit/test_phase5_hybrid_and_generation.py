"""Offline unit tests for Phase 5 hybrid RRF fusion, citation verification, QA metrics, and kappa.

Key entry points: `test_fuse_rrf_and_hybrid_retriever()`, `test_citation_verifier_and_strip()`,
`test_answer_metrics_and_cohens_kappa()`.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from hoproute.contracts.schemas import RetrievalMode, RetrievedChunk
from hoproute.eval.answer_metrics import cohens_kappa, exact_match, normalize_answer, token_f1
from hoproute.generation.citations import extract_cited_chunk_ids, verify_citations
from hoproute.generation.llm_client import LLMClient
from hoproute.generation.synthesizer import GroundedGenerator
from hoproute.retrieval.hybrid import HybridRetriever, fuse_rrf
from tests.unit.test_vector_and_contracts import TokenOverlapReranker


def test_fuse_rrf_and_hybrid_retriever() -> None:
    c1 = RetrievedChunk(
        chunk_id="c1",
        title="A",
        text="Helios Robotics Waterloo",
        score=0.9,
        retrieval_method="vector",
        rank=1,
    )
    c2 = RetrievedChunk(
        chunk_id="c2",
        title="B",
        text="Nadia Vance McGill",
        score=0.7,
        retrieval_method="vector",
        rank=2,
    )
    c3 = RetrievedChunk(
        chunk_id="c3",
        title="C",
        text="McGill University Montreal city",
        score=2.0,
        retrieval_method="graph",
        rank=1,
        entity_ids=["ent_mcgill"],
        metadata={"min_hop": 2},
    )

    fused = fuse_rrf([c1, c2], [c3, c2])
    # c2 appears in both vector and graph lists so RRF boosts it cleanly
    assert fused[0].chunk_id == "c2"
    assert fused[0].retrieval_method == RetrievalMode.HYBRID
    assert "vector_rank" in fused[0].metadata and "graph_rank" in fused[0].metadata

    class _StubRet:
        def __init__(self, name: str, hits: list[RetrievedChunk]) -> None:
            self._name = name
            self._hits = hits

        @property
        def name(self) -> str:
            return self._name

        def retrieve(self, query: str, top_k: int = 10) -> list[RetrievedChunk]:
            return self._hits[:top_k]

    hybrid = HybridRetriever(
        vector_retriever=_StubRet("vec", [c1, c2]),
        graph_retriever=_StubRet("graph", [c3]),
        reranker=TokenOverlapReranker(),
    )
    out = hybrid.retrieve("Which city is McGill University located?", top_k=2)
    assert len(out) == 2
    assert out[0].chunk_id == "c3"


def test_citation_verifier_and_strip() -> None:
    chunks = [
        RetrievedChunk(
            chunk_id="aaaa1111bbbb2222",
            title="T",
            text="Montreal",
            score=1.0,
            retrieval_method="h",
            rank=1,
        ),
        RetrievedChunk(
            chunk_id="cccc3333dddd4444",
            title="T2",
            text="McGill",
            score=0.9,
            retrieval_method="h",
            rank=2,
        ),
    ]
    ans = "Montreal [aaaa1111bbbb2222, cccc3333dddd4444]"
    assert extract_cited_chunk_ids(ans) == ["aaaa1111bbbb2222", "cccc3333dddd4444"]
    chk = verify_citations(ans, chunks)
    assert chk.passed and chk.citation_precision == 1.0

    bad = verify_citations("Montreal [aaaa1111bbbb2222] [deadbeef12345678]", chunks)
    assert not bad.passed
    assert bad.invalid_chunk_ids == ["deadbeef12345678"]
    assert bad.citation_precision == pytest.approx(0.5)

    abstain = verify_citations("ABSTAIN: insufficient evidence", chunks)
    assert abstain.passed

    assert normalize_answer("The Montreal [aaaa1111bbbb2222]!") == "montreal"


def test_answer_metrics_and_cohens_kappa() -> None:
    assert exact_match("1839 [ee91832a8ac6d87f]", "1839") == 1.0
    assert token_f1("Jefferson City, Missouri [abcd1234]", "Jefferson City") > 0.7

    # Perfect and partial agreement checks
    assert cohens_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == pytest.approx(1.0)
    assert cohens_kappa([1, 1, 0, 0, 1, 0], [1, 1, 0, 1, 1, 0]) > 0.6


def test_grounded_generator_abstains_on_empty_context() -> None:
    fake_openai = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace()))
    llm = LLMClient(model="test/model", client=fake_openai)  # type: ignore[arg-type]
    gen = GroundedGenerator(llm)
    out = gen.generate("Unknown question?", [])
    assert out.abstained
    assert out.citation_check.passed
