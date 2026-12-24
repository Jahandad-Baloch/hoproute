"""Offline unit tests for Decision/LLM judges, generators, packed extractor, and VectorRetriever.

Mocks OpenRouter HTTP/OpenAI calls and uses `QdrantClient(":memory:")` so coverage of
`eval/judge.py`, `ingestion/extractor.py`, `generation/synthesizer.py`, and
`retrieval/vector.py` stays above 80% with zero network dependencies.

Key entry points: `test_decision_judge_caching_and_thresholds()`,
`test_extractor_packing_salvage_and_circuit_breaker()`, `test_generators_and_vector_retriever()`.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from qdrant_client import QdrantClient

from hoproute.contracts.schemas import CorpusChunk, RetrievalMode, RetrievedChunk
from hoproute.eval.judge import DecisionFaithfulnessJudge, FaithfulnessJudge
from hoproute.generation.llm_client import LLMClient
from hoproute.generation.synthesizer import ClosedBookBaseline, GroundedGenerator
from hoproute.ingestion.extractor import (
    extract_triples_batch,
    normalize_prompt_text,
    salvage_triples,
)
from hoproute.retrieval.vector import VectorRetriever
from hoproute.vector.qdrant_store import QdrantVectorStore
from tests.unit.test_vector_and_contracts import HashDenseEncoder, HashSparseEncoder


def _make_fake_llm(responses: list[str]) -> tuple[LLMClient, list[dict[str, Any]]]:
    calls: list[dict[str, Any]] = []
    idx = 0

    class _FakeCompletions:
        def create(self, **kwargs: Any) -> Any:
            nonlocal idx
            calls.append(kwargs)
            txt = responses[min(idx, len(responses) - 1)]
            idx += 1
            msg = SimpleNamespace(content=txt)
            usage = SimpleNamespace(
                prompt_tokens=20, completion_tokens=10, model_extra={"cost": 0.0001}
            )
            return SimpleNamespace(
                model=kwargs["model"],
                choices=[SimpleNamespace(message=msg, finish_reason="stop")],
                usage=usage,
            )

    fake_openai = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    return LLMClient(model="test/model", client=fake_openai), calls  # type: ignore[arg-type]


def test_decision_judge_caching_and_thresholds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY is required"):
        DecisionFaithfulnessJudge(api_key="")

    judge = DecisionFaithfulnessJudge(
        model="nvidia/nemotron-3.5-decision-8b",
        api_key="test-key",
        cache_path=tmp_path / "judge_cache.sqlite",
        faithful_threshold=0.70,
        relevant_threshold=0.50,
    )
    chunks = [
        RetrievedChunk(
            chunk_id="c1",
            title="McGill",
            text="Located in Montreal.",
            score=1.0,
            retrieval_method="h",
            rank=1,
        )
    ]

    # Abstention rule short-circuits without HTTP call
    abstain_verdict = judge.evaluate("Where?", "ABSTAIN: insufficient evidence", chunks)
    assert abstain_verdict.faithful == 1
    assert abstain_verdict.relevant == 0
    assert abstain_verdict.judge_model == "abstention_rule"

    post_calls = 0

    def fake_post(payload: dict[str, Any]) -> dict[str, Any]:
        nonlocal post_calls
        post_calls += 1
        return {
            "model": "nvidia/nemotron-3.5-decision-8b-20261208",
            "answers": {
                "faithful": {"type": "noul", "noul": 0.65},
                "relevant": {"type": "noul", "noul": 0.92},
            },
            "usage": {"input_tokens": 120, "output_tokens": 2, "cost": 0.000005},
        }

    monkeypatch.setattr(judge, "_post_decisions", fake_post)

    # 0.65 < 0.70 threshold -> faithful=0; 0.92 >= 0.50 -> relevant=1
    v1 = judge.evaluate("Where is McGill?", "Montreal [c1]", chunks)
    assert v1.faithful == 0 and v1.relevant == 1
    assert v1.faithful_prob == pytest.approx(0.65)
    assert v1.cost_usd == pytest.approx(0.000005)
    assert post_calls == 1

    # Second identical call hits L1 cache at $0
    v2 = judge.evaluate("Where is McGill?", "Montreal [c1]", chunks)
    assert v2.faithful == 0 and v2.cost_usd == 0.0
    assert post_calls == 1


def test_chat_faithfulness_judge(tmp_path: Path) -> None:
    llm, _ = _make_fake_llm(['{"faithful": 1, "relevant": 1, "reason": "Supported."}'])
    judge = FaithfulnessJudge(llm)
    chunks = [
        RetrievedChunk(
            chunk_id="c1",
            title="McGill",
            text="Located in Montreal.",
            score=1.0,
            retrieval_method="h",
            rank=1,
        )
    ]
    assert judge.evaluate("Q?", "ABSTAIN: insufficient evidence", chunks).relevant == 0
    verdict = judge.evaluate("Where is McGill?", "Montreal [c1]", chunks)
    assert verdict.faithful == 1 and verdict.relevant == 1


def test_extractor_packing_salvage_and_circuit_breaker(tmp_path: Path) -> None:
    # Preserves ZWJ (\u200d) while stripping LTR mark (\u200e), BOM (\ufeff), and wiki quotes
    cleaned = normalize_prompt_text("\ufeffHello\u200e ``world''\u200d!")
    assert cleaned == 'Hello "world"\u200d!'

    # Salvage recovers valid triple object when trailing JSON syntax is malformed
    broken_json = (
        '{"triples": [{"subject": "A", "subject_type": "T", "relation": "REL", '
        '"object": "B", "object_type": "T", "confidence": 0.9}, {"subject": "broken"'
    )
    salvaged = salvage_triples(broken_json)
    assert len(salvaged) == 1
    assert salvaged[0].subject == "A" and salvaged[0].object == "B"

    chunks = [
        CorpusChunk(chunk_id="c1", title="T1", text="Alice founded Helios."),
        CorpusChunk(chunk_id="c2", title="T2", text="Helios is in Waterloo."),
    ]
    packed_payload = json.dumps(
        {
            "items": [
                {
                    "chunk_index": 1,
                    "triples": [
                        {
                            "subject": "Alice",
                            "subject_type": "Person",
                            "relation": "FOUNDED",
                            "object": "Helios",
                            "object_type": "Org",
                            "confidence": 0.9,
                        }
                    ],
                },
                {
                    "chunk_index": 2,
                    "triples": [
                        {
                            "subject": "Helios",
                            "subject_type": "Org",
                            "relation": "LOCATED_IN",
                            "object": "Waterloo",
                            "object_type": "City",
                            "confidence": 0.9,
                        }
                    ],
                },
            ]
        }
    )
    llm, _ = _make_fake_llm([packed_payload])
    out_file = tmp_path / "raw_triples.jsonl"
    progress_calls: list[int] = []
    recs = extract_triples_batch(
        chunks=chunks,
        llm=llm,
        output_path=out_file,
        pack_size=2,
        on_progress=lambda i, n, c: progress_calls.append(i),
    )
    assert len(recs) == 2
    assert all(r.error is None for r in recs)
    assert progress_calls == [2]

    # Circuit breaker aborts when consecutive failures reach limit
    class _FailingCompletions:
        def create(self, **kwargs: Any) -> Any:
            raise RuntimeError("API down")

    bad_llm = LLMClient(
        model="test/bad",
        client=SimpleNamespace(chat=SimpleNamespace(completions=_FailingCompletions())),  # type: ignore[arg-type]
    )
    with pytest.raises(RuntimeError, match="Circuit breaker tripped"):
        extract_triples_batch(
            chunks=chunks,
            llm=bad_llm,
            output_path=tmp_path / "fail.jsonl",
            pack_size=1,
            max_consecutive_errors=2,
        )


def test_generators_and_vector_retriever() -> None:
    llm, _ = _make_fake_llm(["Montreal", "Montreal [c1]"])
    cb = ClosedBookBaseline(llm)
    cb_out = cb.generate("Where is McGill?")
    assert cb_out.answer == "Montreal" and not cb_out.abstained

    gen = GroundedGenerator(llm)
    chunks = [
        RetrievedChunk(
            chunk_id="c1",
            title="McGill",
            text="Located in Montreal.",
            score=0.9,
            retrieval_method="v",
            rank=1,
        )
    ]
    g_out = gen.generate("Where is McGill?", chunks)
    assert g_out.citation_check.passed
    assert g_out.citation_check.valid_chunk_ids == ["c1"]

    store = QdrantVectorStore(
        client=QdrantClient(":memory:"),
        collection_name="vec_ret_test",
        dense_encoder=HashDenseEncoder(),
        sparse_encoder=HashSparseEncoder(),
        enable_payload_indexes=False,
    )
    store.upsert_chunks([CorpusChunk(chunk_id="c1", title="McGill", text="Located in Montreal.")])
    ret = VectorRetriever(store, mode=RetrievalMode.VECTOR_HYBRID, rerank=False)
    assert ret.name == "vector_hybrid"
    assert ret.retrieve("Montreal McGill", top_k=1)[0].chunk_id == "c1"
