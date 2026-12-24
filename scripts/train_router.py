#!/usr/bin/env python3
"""Train, evaluate, and register the HopRoute learned query router in MLflow.

Evaluates retrievers on `router_train` (600 Qs) to determine ground-truth cheapest
sufficient routes, trains LightGBM vs. LogisticRegression, and promotes the winner to `@champion`.

Key entry points: `main()`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from rich.console import Console

from hoproute.contracts.config import get_settings
from hoproute.contracts.schemas import NormalizedQuestion, RetrievalMode
from hoproute.eval.ablation import load_questions_jsonl
from hoproute.eval.metrics import full_support_recall_at_k
from hoproute.graph.neo4j_store import Neo4jGraphStore
from hoproute.retrieval import BaseRetriever, GraphRetriever, HybridRetriever, VectorRetriever
from hoproute.router import train_and_register_router
from hoproute.vector import CrossEncoderReranker, DenseEncoder, QdrantVectorStore, SparseEncoder


def determine_cheapest_label(
    q: NormalizedQuestion,
    vector_ret: BaseRetriever,
    graph_ret: BaseRetriever,
    hybrid_ret: BaseRetriever,
) -> RetrievalMode:
    """Assign cheapest sufficient retrieval mode that achieves Full-Support Recall == 1.0."""
    # 1. Test Vector (cheapest: ~30-50ms)
    v_hits = [c.chunk_id for c in vector_ret.retrieve(q.question, top_k=10)]
    if full_support_recall_at_k(v_hits, q.gold_chunk_ids, k=10) == 1.0:
        return RetrievalMode.VECTOR_HYBRID

    # 2. Test Graph (medium: ~200ms)
    g_hits = [c.chunk_id for c in graph_ret.retrieve(q.question, top_k=10)]
    if full_support_recall_at_k(g_hits, q.gold_chunk_ids, k=10) == 1.0:
        return RetrievalMode.GRAPH

    # 3. Default to Hybrid
    return RetrievalMode.HYBRID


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

    # Initialize retrievers
    dense = DenseEncoder(
        settings.dense_model, cache_dir=settings.fastembed_cache_dir, threads=settings.onnx_threads
    )
    sparse = SparseEncoder(
        settings.sparse_model, cache_dir=settings.fastembed_cache_dir, threads=settings.onnx_threads
    )
    reranker = CrossEncoderReranker(
        settings.reranker_model,
        cache_dir=settings.fastembed_cache_dir,
        threads=settings.onnx_threads,
    )
    vec_store = QdrantVectorStore.from_url(
        url=settings.qdrant_url,
        collection_name=settings.qdrant_collection,
        dense_encoder=dense,
        sparse_encoder=sparse,
        reranker=reranker,
    )
    graph_store = Neo4jGraphStore.from_uri(
        uri=settings.neo4j_uri, user=settings.neo4j_user, password=settings.neo4j_password
    )

    vec_ret = VectorRetriever(vec_store, mode=RetrievalMode.VECTOR_HYBRID, rerank=False)
    graph_ret = GraphRetriever(graph_store, encoder=dense, max_hops=2)
    hybrid_ret = HybridRetriever(vec_ret, graph_ret, reranker=reranker, rerank_candidates=15)

    console.print(f"[bold]Labeling {len(train_qs)} router_train queries...[/bold]")
    train_labels = [determine_cheapest_label(q, vec_ret, graph_ret, hybrid_ret) for q in train_qs]

    console.print(f"[bold]Labeling {len(dev_qs)} dev validation queries...[/bold]")
    val_labels = [determine_cheapest_label(q, vec_ret, graph_ret, hybrid_ret) for q in dev_qs]

    # Train competing classifiers & promote winner in MLflow
    _router, res = train_and_register_router(
        train_queries=[q.question for q in train_qs],
        train_labels=train_labels,
        val_queries=[q.question for q in dev_qs],
        val_labels=val_labels,
        experiment_name=f"{settings.mlflow_experiment_name}-router",
        register_model_name="hoproute-router",
    )

    console.print(
        f"[green bold]Champion router promoted to MLflow @champion[/green bold]: "
        f"model={res.model_name}, macro_f1={res.macro_f1:.4f}, "
        f"graph_skip_rate={res.graph_skip_rate:.1%}"
    )
    graph_store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
