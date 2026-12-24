"""Unit tests for Phase 4 LLM client, grounding gate, entity resolution, and GraphRetriever.

Runs completely offline with temporary SQLite caches, hash encoders, and fake Neo4j
sessions so CI verifies KG logic with zero external API calls or Docker containers.

Key entry points:
`test_llm_client_cache_and_fallback()`, `test_grounding_gate_accepts_and_rejects()`,
`test_entity_resolver_two_stage_merge()`, `test_graph_retriever_scoring_and_lucene_escape()`.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from hoproute.contracts.schemas import CorpusChunk, ExtractedTriple, RetrievalMode
from hoproute.generation.llm_client import (
    LLMClient,
    LLMRequestConfig,
    normalize_openrouter_model,
)
from hoproute.graph.neo4j_store import Neo4jGraphStore
from hoproute.ingestion.extractor import RawChunkExtraction
from hoproute.ingestion.grounding import verify_extractions, verify_triple_grounding
from hoproute.ingestion.resolver import TwoStageEntityResolver
from hoproute.retrieval.graph import GraphRetriever, escape_lucene, extract_query_candidates
from tests.unit.test_vector_and_contracts import HashDenseEncoder


def test_llm_client_cache_and_fallback(tmp_path: Path) -> None:
    assert normalize_openrouter_model("openrouter/z-ai/glm-5.3:free") == "z-ai/glm-5.3:free"
    assert (
        normalize_openrouter_model("nvidia/nemotron-3.5-lightning")
        == "nvidia/nemotron-3.5-lightning"
    )

    with pytest.raises(ValueError, match="API key is missing or empty"):
        LLMClient(model="nvidia/nemotron-3.5-lightning", api_key="")

    calls: list[dict[str, Any]] = []

    class _FakeCompletions:
        def create(self, **kwargs: Any) -> Any:
            calls.append(kwargs)
            model = str(kwargs["model"])
            if "primary" in model:
                raise RuntimeError("429 rate limited")
            msg = SimpleNamespace(content='```json\n{"triples": []}\n```')
            usage = SimpleNamespace(
                prompt_tokens=12, completion_tokens=5, model_extra={"cost": 0.00012}
            )
            return SimpleNamespace(model=model, choices=[SimpleNamespace(message=msg)], usage=usage)

    fake_openai = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))

    client = LLMClient(
        model="openrouter/org/primary:free",
        fallback_models=["org/backup:free"],
        cache_path=tmp_path / "cache.sqlite",
        config=LLMRequestConfig(reasoning_effort="low", provider_sort="latency"),
        client=fake_openai,  # type: ignore[arg-type]
    )
    msgs = [{"role": "user", "content": "Extract"}]
    first = client.complete(msgs, json_mode=True)
    assert not first.cached
    assert first.model == "org/backup:free"
    assert first.cost_usd == pytest.approx(0.00012)
    assert calls[0]["extra_body"]["provider"]["sort"] == "latency"
    assert calls[0]["extra_headers"]["X-OpenRouter-Cache"] == "true"

    # Second identical call hits L1 SQLite cache without calling OpenAI client
    second = client.complete(msgs, json_mode=True)
    assert second.cached
    assert len(calls) == 2


def test_grounding_gate_accepts_and_rejects() -> None:
    chunk = CorpusChunk(
        chunk_id="chk_1",
        title="Helios Robotics",
        text="Helios Robotics was founded in 2018 in Waterloo by Nadia Vance.",
    )
    valid = ExtractedTriple(
        subject="Helios Robotics",
        relation="founded in",
        object="Waterloo",
        confidence=0.95,
    )
    ok, verified, reason = verify_triple_grounding(valid, chunk)
    assert ok and reason is None
    assert verified is not None
    assert verified.relation == "FOUNDED_IN"
    assert verified.source_chunk_id == "chk_1"

    hallucinated = ExtractedTriple(
        subject="Helios Robotics",
        relation="ACQUIRED_BY",
        object="Acme Corp",
    )
    ok2, v2, reason2 = verify_triple_grounding(hallucinated, chunk)
    assert not ok2 and v2 is None and reason2 == "object_ungrounded"

    self_loop = ExtractedTriple(subject="Waterloo", relation="SAME_AS", object="waterloo")
    ok3, _, reason3 = verify_triple_grounding(self_loop, chunk)
    assert not ok3 and reason3 == "self_loop"

    raw = [
        RawChunkExtraction(chunk_id="chk_1", title="Helios Robotics", triples=[valid, hallucinated])
    ]
    kept, rejected = verify_extractions(raw, {"chk_1": chunk})
    assert len(kept) == 1 and len(rejected) == 1


def test_entity_resolver_two_stage_merge() -> None:
    chunk = CorpusChunk(
        chunk_id="chk_2",
        title="McGill",
        text="Nadia Vance graduated from McGill University in Montreal and The McGill University.",
    )
    t1 = ExtractedTriple(subject="Nadia Vance", relation="ATTENDED", object="McGill University")
    t2 = ExtractedTriple(
        subject="nadia vance", relation="STUDIED_AT", object="The McGill University"
    )
    kept, _ = verify_extractions(
        [RawChunkExtraction(chunk_id="chk_2", title="McGill", triples=[t1, t2])],
        {"chk_2": chunk},
    )

    resolver = TwoStageEntityResolver(encoder=HashDenseEncoder(), similarity_threshold=0.88)
    entities, edges, mentions = resolver.resolve(kept)

    # "Nadia Vance" + "nadia vance" and "McGill University" + "The McGill University" merge cleanly
    assert len(entities) == 2
    assert len(edges) == 2
    assert all(e.source_chunk_id == "chk_2" for e in edges)
    assert len(mentions["chk_2"]) == 2


def test_graph_retriever_scoring_and_lucene_escape() -> None:
    assert escape_lucene("The Family Honor (1917 Film)") == r"The Family Honor \(1917 Film\)"
    cands = extract_query_candidates("Where did Nadia Vance attend McGill University?")
    assert "Nadia Vance" in cands
    assert "McGill University" in cands

    class _FakeResult:
        def __init__(self, rows: list[dict[str, Any]]) -> None:
            self._rows = rows

        def __iter__(self) -> Any:
            return iter(self._rows)

        def single(self) -> dict[str, Any] | None:
            return self._rows[0] if self._rows else None

    class _FakeSession:
        def __enter__(self) -> _FakeSession:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def run(self, cypher: str, **params: Any) -> _FakeResult:
            if "FULLTEXT INDEX entity_name_ft" in cypher:
                return _FakeResult(
                    [
                        {
                            "entity_id": "ent_nadia",
                            "canonical_name": "Nadia Vance",
                            "embedding": [],
                            "score": 3.0,
                        }
                    ]
                )
            if "MATCH (c:Chunk)-[:MENTIONS]" in cypher:
                return _FakeResult(
                    [{"seed_id": "ent_nadia", "chunk_id": "chk_a", "entity_id": "ent_nadia"}]
                )
            if "AS item" in cypher and "$seed_ids" in cypher:
                return _FakeResult(
                    [
                        {
                            "seed_id": "ent_nadia",
                            "chunk_id": "chk_b",
                            "conf": 0.9,
                            "neighbor_id": "ent_mcgill",
                        }
                    ]
                )
            if "$n1_ids" in cypher:
                return _FakeResult(
                    [
                        {
                            "via_id": "ent_mcgill",
                            "chunk_id": "chk_c",
                            "conf": 0.9,
                            "neighbor_id": "ent_montreal",
                        }
                    ]
                )
            if "RETURN c.chunk_id AS chunk_id" in cypher:
                return _FakeResult(
                    [
                        {
                            "chunk_id": "chk_a",
                            "title": "Helios",
                            "text": "Nadia Vance founded Helios.",
                        },
                        {
                            "chunk_id": "chk_b",
                            "title": "Nadia",
                            "text": "Nadia Vance attended McGill.",
                        },
                        {"chunk_id": "chk_c", "title": "McGill", "text": "McGill is in Montreal."},
                    ]
                )
            return _FakeResult([])

    class _FakeDriver:
        def session(self, database: str = "neo4j") -> _FakeSession:
            return _FakeSession()

        def close(self) -> None:
            return None

        def verify_connectivity(self) -> None:
            return None

    store = Neo4jGraphStore(driver=_FakeDriver())  # type: ignore[arg-type]
    retriever = GraphRetriever(graph_store=store, max_hops=2)
    hits = retriever.retrieve("In which city is the university attended by Nadia Vance?", top_k=5)

    assert len(hits) == 3
    assert hits[0].retrieval_method == RetrievalMode.GRAPH
    assert {h.chunk_id for h in hits} == {"chk_a", "chk_b", "chk_c"}
