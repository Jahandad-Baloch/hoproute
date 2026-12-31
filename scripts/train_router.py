#!/usr/bin/env python3
"""Train, evaluate, and register the HopRoute learned query router in MLflow.

Resumably labels `router_train` (600 Qs) and `dev` (150 Qs) with disk checkpointing,
trains competing classifiers, logs to MLflow, and promotes the winner to `@champion`.

Key entry points: `main()`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rich.console import Console
from rich.progress import track

from hoproute.contracts.config import get_settings
from hoproute.contracts.schemas import NormalizedQuestion, RetrievalMode
from hoproute.eval.ablation import load_questions_jsonl
from hoproute.eval.metrics import full_support_recall_at_k
from hoproute.graph.neo4j_store import Neo4jGraphStore
from hoproute.retrieval import BaseRetriever, GraphRetriever, HybridRetriever, VectorRetriever
from hoproute.router import train_and_register_router
from hoproute.vector import DenseEncoder, QdrantVectorStore, SparseEncoder


def determine_cheapest_label(
    q: NormalizedQuestion,
    vector_ret: BaseRetriever,
    hybrid_fast_ret: BaseRetriever,
) -> RetrievalMode:
    v_hits = [c.chunk_id for c in vector_ret.retrieve(q.question, top_k=10)]
    if full_support_recall_at_k(v_hits, q.gold_chunk_ids, k=10) == 1.0:
        return RetrievalMode.VECTOR_HYBRID

    hf_hits = [c.chunk_id for c in hybrid_fast_ret.retrieve(q.question, top_k=10)]
    if full_support_recall_at_k(hf_hits, q.gold_chunk_ids, k=10) == 1.0:
        return RetrievalMode.HYBRID_FAST

    return RetrievalMode.HYBRID


def get_or_generate_labels(
    questions: list[NormalizedQuestion],
    cache_file: Path,
    vector_ret: BaseRetriever,
    graph_ret: BaseRetriever,
    description: str,
) -> list[RetrievalMode]:
    """Load cached silver labels or compute and checkpoint them to JSONL."""
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[str, RetrievalMode] = {}
    if cache_file.exists():
        with cache_file.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    existing[item["id"]] = RetrievalMode(item["label"])

    labels: list[RetrievalMode] = []
    pending = [q for q in questions if q.id not in existing]

    if pending:
        with cache_file.open("a", encoding="utf-8") as f:
            for q in track(pending, description=description):
                lbl = determine_cheapest_label(q, vector_ret, graph_ret)
                existing[q.id] = lbl
                f.write(json.dumps({"id": q.id, "label": str(lbl)}) + "\n")
                f.flush()

    for q in questions:
        labels.append(existing[q.id])
    return labels


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and register HopRoute Query Router.")
    parser.add_argument("--limit-train", type=int, default=None, help="Cap training questions")
    parser.add_argument("--limit-val", type=int, default=None, help="Cap validation questions")
    args = parser.parse_args()

    console = Console()
    settings = get_settings()

    train_qs = load_questions_jsonl(Path("data/processed/router_train.jsonl"))
    dev_qs = load_questions_jsonl(Path("data/processed/dev.jsonl"))
    if args.limit_train:
        train_qs = train_qs[: args.limit_train]
    if args.limit_val:
        dev_qs = dev_qs[: args.limit_val]

    dense = DenseEncoder(
        settings.dense_model, cache_dir=settings.fastembed_cache_dir, threads=settings.onnx_threads
    )
    sparse = SparseEncoder(
        settings.sparse_model, cache_dir=settings.fastembed_cache_dir, threads=settings.onnx_threads
    )

    vec_store = QdrantVectorStore.from_url(
        url=settings.qdrant_url,
        collection_name=settings.qdrant_collection,
        dense_encoder=dense,
        sparse_encoder=sparse,
        reranker=None,
    )
    graph_store = Neo4jGraphStore.from_uri(
        uri=settings.neo4j_uri, user=settings.neo4j_user, password=settings.neo4j_password
    )

    vec_ret = VectorRetriever(vec_store, mode=RetrievalMode.VECTOR_HYBRID, rerank=False)
    graph_ret = GraphRetriever(graph_store, encoder=dense, max_hops=2)
    hybrid_fast_ret = HybridRetriever(vec_ret, graph_ret, reranker=None)

    train_labels = get_or_generate_labels(
        train_qs,
        Path("data/processed/router_train_labels_v21.jsonl"),
        vec_ret,
        hybrid_fast_ret,
        f"Labeling router_train ({len(train_qs)} Qs)",
    )
    val_labels = get_or_generate_labels(
        dev_qs,
        Path("data/processed/router_dev_labels_v21.jsonl"),
        vec_ret,
        hybrid_fast_ret,
        f"Labeling dev ({len(dev_qs)} Qs)",
    )

    _router, res = train_and_register_router(
        train_queries=[q.question for q in train_qs],
        train_labels=train_labels,
        val_queries=[q.question for q in dev_qs],
        val_labels=val_labels,
        experiment_name=f"{settings.mlflow_experiment_name}-router",
        register_model_name="hoproute-router",
        tracking_uri=settings.mlflow_tracking_uri,
    )

    console.print(
        f"[green bold]Champion router promoted to MLflow @champion[/green bold]: "
        f"model={res.model_name}, version=v{res.model_version}, run_id={res.run_id[:8]}, "
        f"macro_f1={res.macro_f1:.4f}, graph_skip_rate={res.graph_skip_rate:.1%}"
    )

    graph_store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
