"""Unit tests for the MLflow vector ablation runner and report formatting.

Uses `QdrantClient(":memory:")` and monkeypatched MLflow calls to verify metric
sanitization (`@` -> `_at_`), warmup execution, and summary table generation.

Key entry points: `test_run_vector_ablation_logs_sanitized_mlflow_metrics()`.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from qdrant_client import QdrantClient

from hoproute.contracts.schemas import CorpusChunk, NormalizedQuestion, RetrievalMode
from hoproute.eval import ablation as ablation_mod
from hoproute.eval.ablation import (
    AblationConfig,
    _flatten_metrics,
    _sanitize_mlflow_metric_name,
    load_chunks_jsonl,
    load_questions_jsonl,
    run_vector_ablation,
)
from hoproute.vector.qdrant_store import QdrantVectorStore
from tests.unit.test_vector_and_contracts import (
    HashDenseEncoder,
    HashSparseEncoder,
    TokenOverlapReranker,
)


def test_sanitize_and_flatten_metrics() -> None:
    assert _sanitize_mlflow_metric_name("recall@10") == "recall_at_10"
    summary: dict[str, Any] = {
        "overall": {"recall@10": 0.8, "full_support_recall@10": 0.6},
        "by_hop": {"3plus_hop": {"mrr@10": 0.7}},
    }
    flat = _flatten_metrics(summary)
    assert flat == {
        "recall_at_10": 0.8,
        "full_support_recall_at_10": 0.6,
        "hop_3plus_hop__mrr_at_10": 0.7,
    }
    assert all("@" not in k for k in flat)


def test_run_vector_ablation_logs_sanitized_mlflow_metrics(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    chunks_path = tmp_path / "corpus.jsonl"
    questions_path = tmp_path / "questions.jsonl"

    chunks = [
        CorpusChunk(chunk_id="c1", title="Alpha", text="Alpha robotics located in Waterloo."),
        CorpusChunk(chunk_id="c2", title="Beta", text="Beta foundry supplies silicon wafers."),
    ]
    questions = [
        NormalizedQuestion(
            id="q1",
            dataset="sample",
            split="dev",
            question="Where is Alpha robotics located in Waterloo?",
            answer="Waterloo",
            question_type="single",
            hop_count=1,
            gold_chunk_ids=["c1"],
        ),
        NormalizedQuestion(
            id="q2",
            dataset="sample",
            split="dev",
            question="Which foundry supplies silicon wafers?",
            answer="Beta",
            question_type="bridge",
            hop_count=3,
            gold_chunk_ids=["c2"],
        ),
    ]
    chunks_path.write_text("\n".join(c.model_dump_json() for c in chunks) + "\n", encoding="utf-8")
    questions_path.write_text(
        "\n".join(q.model_dump_json() for q in questions) + "\n", encoding="utf-8"
    )

    loaded_chunks = load_chunks_jsonl(chunks_path)
    loaded_questions = load_questions_jsonl(questions_path)
    assert len(loaded_chunks) == 2 and len(loaded_questions) == 2

    store = QdrantVectorStore(
        client=QdrantClient(":memory:"),
        collection_name="ablation_unit_test",
        dense_encoder=HashDenseEncoder(),
        sparse_encoder=HashSparseEncoder(),
        reranker=TokenOverlapReranker(),
        enable_payload_indexes=False,
    )
    store.upsert_chunks(loaded_chunks)

    logged_runs: list[dict[str, Any]] = []
    logged_texts: list[tuple[str, str]] = []

    class _FakeRunCtx:
        def __init__(self, run_name: str, idx: int) -> None:
            self.info = SimpleNamespace(run_id=f"run_{idx:08d}")
            self._rec: dict[str, Any] = {
                "run_name": run_name,
                "params": {},
                "metrics": {},
            }

        def __enter__(self) -> _FakeRunCtx:
            logged_runs.append(self._rec)
            return self

        def __exit__(self, *args: object) -> None:
            return None

    run_counter = 0

    def _start_run(run_name: str) -> _FakeRunCtx:
        nonlocal run_counter
        run_counter += 1
        return _FakeRunCtx(run_name, run_counter)

    monkeypatch.setattr(ablation_mod.mlflow, "set_tracking_uri", lambda uri: None)
    monkeypatch.setattr(ablation_mod.mlflow, "set_experiment", lambda name: None)
    monkeypatch.setattr(ablation_mod.mlflow, "start_run", _start_run)
    monkeypatch.setattr(
        ablation_mod.mlflow, "log_params", lambda p: logged_runs[-1]["params"].update(p)
    )
    monkeypatch.setattr(
        ablation_mod.mlflow, "log_metrics", lambda m: logged_runs[-1]["metrics"].update(m)
    )
    monkeypatch.setattr(ablation_mod.mlflow, "log_dict", lambda d, path: None)
    monkeypatch.setattr(
        ablation_mod.mlflow, "log_text", lambda txt, path: logged_texts.append((path, txt))
    )

    configs = (
        AblationConfig(name="dense_only", mode=RetrievalMode.VECTOR_DENSE, rerank=False),
        AblationConfig(
            name="hybrid_rrf_rerank",
            mode=RetrievalMode.VECTOR_HYBRID,
            rerank=True,
            rerank_candidates=2,
        ),
    )
    results = run_vector_ablation(
        store=store,
        questions=loaded_questions,
        split_name="unit",
        experiment_name="hoproute-unit",
        tracking_uri="http://localhost:5000",
        configs=configs,
        ks=(5,),
        warmup=True,
    )

    assert len(results) == 2
    assert len(logged_runs) == 3  # 2 config runs + 1 summary run
    assert "recall_at_5" in logged_runs[0]["metrics"]
    assert all("@" not in k for k in logged_runs[0]["metrics"])
    assert any(path == "comparison_table.md" and "dense_only" in txt for path, txt in logged_texts)
