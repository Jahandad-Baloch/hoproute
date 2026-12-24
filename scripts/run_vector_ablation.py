#!/usr/bin/env python3
"""CLI runner for Qdrant + FastEmbed vector retrieval ablations logged to MLflow.

Evaluates dense-only, sparse-only, hybrid RRF, and cross-encoder reranked configs
on either the offline `data/sample/` fixture (`:memory:`) or frozen `dev`/`router_train` splits.

Key entry points: `main()`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from qdrant_client import QdrantClient
from rich.console import Console
from rich.table import Table

from hoproute.contracts.config import get_settings
from hoproute.eval.ablation import (
    DEFAULT_VECTOR_ABLATIONS,
    AblationConfig,
    load_chunks_jsonl,
    load_questions_jsonl,
    run_vector_ablation,
)
from hoproute.vector import (
    CrossEncoderReranker,
    DenseEncoder,
    QdrantVectorStore,
    SparseEncoder,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="HopRoute Vector Retrieval Ablation Runner")
    parser.add_argument(
        "--profile",
        choices=["a", "b"],
        default="a",
        help="Model/collection profile from .env (a=Granite+BM25, b=Qwen3+SPLADE)",
    )
    parser.add_argument(
        "--rerank-candidates",
        type=int,
        default=25,
        help="Candidate pool size passed to the cross-encoder reranker",
    )
    parser.add_argument(
        "--sample", action="store_true", help="Run on data/sample/ with :memory: Qdrant"
    )
    parser.add_argument("--split", choices=["dev", "router_train"], default="dev")
    parser.add_argument("--recreate-index", action="store_true", help="Recreate Qdrant collection")
    parser.add_argument(
        "--skip-upsert", action="store_true", help="Reuse already indexed collection"
    )
    parser.add_argument(
        "--upsert-only",
        action="store_true",
        help="Index corpus into Qdrant without loading reranker or running evaluation",
    )
    parser.add_argument(
        "--batch-size", type=int, default=16, help="Batch size for chunk embedding/upsert"
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Optional cap on number of questions"
    )
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1.")
    if args.upsert_only and args.skip_upsert:
        parser.error("--upsert-only and --skip-upsert cannot be used together.")
    if args.upsert_only and args.sample:
        parser.error("--upsert-only cannot be used with ephemeral --sample (:memory:) Qdrant.")

    settings = get_settings()
    console = Console()

    if args.sample:
        chunks_path = Path("data/sample/corpus.jsonl")
        questions_path = Path("data/sample/questions.jsonl")
        split_name = "sample"
        client = QdrantClient(":memory:")
        collection_name = "hoproute_sample"
    else:
        chunks_path = Path("data/processed/corpus.jsonl")
        questions_path = Path(f"data/processed/{args.split}.jsonl")
        split_name = args.split
        client = QdrantClient(url=settings.qdrant_url, timeout=30)
        collection_name = settings.qdrant_collection

    if args.sample:
        dense_model = settings.dense_model
        sparse_model = settings.sparse_model
    elif args.profile == "b":
        collection_name = settings.qdrant_collection_b
        dense_model = settings.dense_model_b
        sparse_model = settings.sparse_model_b
    else:
        dense_model = settings.dense_model
        sparse_model = settings.sparse_model

    reranker_label = "skipped (--upsert-only)" if args.upsert_only else settings.reranker_model
    console.print(
        f"[bold]Initializing encoders[/bold]: dense={dense_model}, "
        f"sparse={sparse_model}, reranker={reranker_label}"
    )

    dense = DenseEncoder(
        dense_model,
        cache_dir=settings.fastembed_cache_dir,
        threads=settings.onnx_threads,
    )
    sparse = SparseEncoder(
        sparse_model,
        cache_dir=settings.fastembed_cache_dir,
        threads=settings.onnx_threads,
    )
    reranker: CrossEncoderReranker | None = None
    if not args.upsert_only:
        reranker = CrossEncoderReranker(
            settings.reranker_model,
            cache_dir=settings.fastembed_cache_dir,
            threads=settings.onnx_threads,
        )

    store = QdrantVectorStore(
        client=client,
        collection_name=collection_name,
        dense_encoder=dense,
        sparse_encoder=sparse,
        reranker=reranker,
        enable_payload_indexes=not args.sample,
    )

    if args.recreate_index:
        store.ensure_collection(recreate=True)

    if not args.skip_upsert:
        chunks = load_chunks_jsonl(chunks_path)
        console.print(
            f"Upserting {len(chunks)} chunks into '{collection_name}' "
            f"(batch_size={args.batch_size})..."
        )
        upserted = store.upsert_chunks(chunks, batch_size=args.batch_size)
        console.print(f"[green]Upsert complete[/green]: {upserted} points indexed.")

    if args.upsert_only:
        console.print("Exiting after upsert (--upsert-only).")
        return 0

    questions = load_questions_jsonl(questions_path)
    if args.limit is not None:
        questions = questions[: args.limit]

    console.print(f"Evaluating {len(questions)} questions on split '{split_name}'...")
    configs = tuple(
        AblationConfig(
            name=c.name, mode=c.mode, rerank=c.rerank, rerank_candidates=args.rerank_candidates
        )
        for c in DEFAULT_VECTOR_ABLATIONS
    )
    results = run_vector_ablation(
        store=store,
        questions=questions,
        split_name=split_name,
        experiment_name=settings.mlflow_experiment_name,
        tracking_uri=settings.mlflow_tracking_uri,
        configs=configs,
    )

    table = Table(title=f"HopRoute Vector Ablation ({split_name})")
    for col in ("Config", "Recall@10", "Full-Support@10", "MRR@10", "nDCG@10", "p95 (ms)"):
        table.add_column(col, justify="right" if col != "Config" else "left")

    for r in results:
        ov = r["summary"]["overall"]
        table.add_row(
            r["config"],
            f"{ov.get('recall@10', 0.0):.4f}",
            f"{ov.get('full_support_recall@10', 0.0):.4f}",
            f"{ov.get('mrr@10', 0.0):.4f}",
            f"{ov.get('ndcg@10', 0.0):.4f}",
            f"{ov.get('latency_p95_ms', 0.0):.1f}",
        )
    console.print(table)
    console.print(f"Logged runs to MLflow: {settings.mlflow_tracking_uri}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
