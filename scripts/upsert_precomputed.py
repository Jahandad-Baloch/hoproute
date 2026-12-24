#!/usr/bin/env python3
"""Upsert Colab-computed dense + sparse chunk vectors into local Qdrant.

Key entry points: `main()`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from qdrant_client import QdrantClient, models
from rich.console import Console

from hoproute.contracts.config import get_settings
from hoproute.vector.qdrant_store import QdrantVectorStore, chunk_id_to_point_id


def main() -> int:
    parser = argparse.ArgumentParser(description="Load precomputed vectors into Qdrant.")
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--collection", type=str, default=None)
    parser.add_argument("--recreate-index", action="store_true")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--sparse-model", type=str, default="prithivida/Splade_PP_en_v1")
    # parser.add_argument("--corpus", type=Path, default=Path("data/processed/corpus.jsonl"))
    # parser.add_argument("--collection", type=str, required=True)
    # parser.add_argument("--dense-model", type=str, required=True)
    args = parser.parse_args()

    settings = get_settings()
    collection = args.collection or settings.qdrant_collection_b
    client = QdrantClient(url=settings.qdrant_url, timeout=60)
    console = Console()

    table = pq.read_table(args.parquet)
    rows: list[dict[str, Any]] = table.to_pylist()
    if not rows:
        console.print("[red]Empty parquet file.[/red]")
        return 1

    dim = len(rows[0]["dense"])
    if args.recreate_index and client.collection_exists(collection):
        client.delete_collection(collection)

    if not client.collection_exists(collection):
        client.create_collection(
            collection_name=collection,
            vectors_config={
                QdrantVectorStore.DENSE_VECTOR_NAME: models.VectorParams(
                    size=dim, distance=models.Distance.COSINE
                )
            },
            sparse_vectors_config={
                QdrantVectorStore.SPARSE_VECTOR_NAME: models.SparseVectorParams(
                    modifier=models.Modifier.NONE,  # SPLADE bakes weights in
                )
            },
        )
        client.create_payload_index(
            collection_name=collection,
            field_name="chunk_id",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )

    total = 0
    for start in range(0, len(rows), args.batch_size):
        batch = rows[start : start + args.batch_size]
        points = [
            models.PointStruct(
                id=chunk_id_to_point_id(r["chunk_id"]),
                vector={
                    QdrantVectorStore.DENSE_VECTOR_NAME: r["dense"],
                    QdrantVectorStore.SPARSE_VECTOR_NAME: models.SparseVector(
                        indices=r["sparse_indices"],
                        values=r["sparse_values"],
                    ),
                },
                payload={
                    "chunk_id": r["chunk_id"],
                    "title": r["title"],
                    "text": r["text"],
                    "source_datasets": r["source_datasets"],
                },
            )
            for r in batch
        ]
        client.upsert(collection_name=collection, points=points, wait=True)
        total += len(points)

    console.print(f"[green]Upserted {total} precomputed points into '{collection}'.[/green]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
