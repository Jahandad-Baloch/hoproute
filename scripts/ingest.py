#!/usr/bin/env python3
"""Idempotent ingestion CLI for Phase 4 KG extraction, verification, resolution, and loading.

Supports both hosted OpenRouter extraction (`--extract`) and offline Colab T4 batch
triples (`--triples-file`), audits grounding rejection and 2Wiki evidence recall, and
loads Neo4j (and optionally Qdrant) idempotently.

Key entry points: `main()`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rich.console import Console

from hoproute.contracts.config import get_settings
from hoproute.contracts.schemas import CorpusChunk
from hoproute.eval.ablation import load_chunks_jsonl, load_questions_jsonl
from hoproute.generation.llm_client import LLMClient, LLMRequestConfig
from hoproute.graph.neo4j_store import Neo4jGraphStore
from hoproute.ingestion.extractor import (
    RawChunkExtraction,
    extract_triples_batch,
    load_raw_triples_jsonl,
)
from hoproute.ingestion.grounding import normalize_surface, verify_extractions
from hoproute.ingestion.resolver import TwoStageEntityResolver
from hoproute.vector import DenseEncoder, QdrantVectorStore, SparseEncoder


def audit_2wiki_recall(
    verified_by_chunk: dict[str, list[tuple[str, str]]],
    questions_path: Path,
) -> dict[str, float]:
    """Measure triple recall against 2WikiMultihopQA's gold `evidences` triples."""
    if not questions_path.exists():
        return {}
    questions = [
        q for q in load_questions_jsonl(questions_path) if q.dataset == "2wiki" and q.evidences
    ]
    if not questions:
        return {}

    total_gold = 0
    matched_gold = 0
    for q in questions:
        cand_pairs: list[tuple[str, str]] = []
        for cid in q.gold_chunk_ids:
            cand_pairs.extend(verified_by_chunk.get(cid, []))
        for ev in q.evidences:
            if len(ev) < 3:
                continue
            g_subj, g_obj = normalize_surface(ev[0]), normalize_surface(ev[2])
            total_gold += 1
            if any(
                (g_subj in s or s in g_subj) and (g_obj in o or o in g_obj) for s, o in cand_pairs
            ):
                matched_gold += 1

    return {
        "2wiki_gold_triples": float(total_gold),
        "2wiki_matched_triples": float(matched_gold),
        "2wiki_pair_recall": (matched_gold / total_gold) if total_gold else 0.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="HopRoute Phase 4 KG + Vector Ingestion")
    parser.add_argument("--sample", action="store_true", help="Ingest data/sample/ fixture")
    parser.add_argument("--extract", action="store_true", help="Run OpenRouter triple extraction")
    parser.add_argument(
        "--triples-file", type=Path, default=Path("data/processed/raw_triples.jsonl")
    )
    parser.add_argument("--limit", type=int, default=None, help="Cap chunks (e.g., 100 for pilot)")
    parser.add_argument("--load-neo4j", action="store_true", help="Upsert verified KG into Neo4j")
    parser.add_argument("--clear-neo4j", action="store_true", help="Clear Neo4j before upsert")
    parser.add_argument("--load-qdrant", action="store_true", help="Also upsert chunks into Qdrant")
    parser.add_argument("--sim-threshold", type=float, default=0.90)
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Concurrent OpenRouter workers (e.g. 6-8 for paid models)",
    )
    parser.add_argument(
        "--max-tokens", type=int, default=900, help="Max completion tokens per chunk"
    )
    parser.add_argument(
        "--extract-only", action="store_true", help="Stop after writing raw_triples.jsonl"
    )
    parser.add_argument("--pack-size", type=int, default=5, help="Chunks packed per API request")
    parser.add_argument(
        "--max-consecutive-errors", type=int, default=20, help="Circuit breaker limit"
    )

    args = parser.parse_args()

    settings = get_settings()
    console = Console()

    chunks_path = (
        Path("data/sample/corpus.jsonl") if args.sample else Path("data/processed/corpus.jsonl")
    )
    triples_path = Path("data/sample/raw_triples.jsonl") if args.sample else args.triples_file

    chunks: list[CorpusChunk] = load_chunks_jsonl(chunks_path)
    if args.limit is not None:
        chunks = chunks[: args.limit]
    chunks_by_id = {c.chunk_id: c for c in chunks}

    extractions: list[RawChunkExtraction]
    if args.extract:
        fallbacks = [m.strip() for m in settings.llm_fallback_models.split(",") if m.strip()]
        is_free = ":free" in settings.llm_model
        llm_cfg = LLMRequestConfig(
            reasoning_effort=settings.llm_reasoning_effort,
            provider_sort=settings.llm_provider_sort,
            require_parameters=settings.llm_require_parameters,
            zdr=settings.llm_zdr,
            openrouter_cache=settings.openrouter_cache,
            openrouter_cache_ttl=settings.openrouter_cache_ttl,
        )
        llm = LLMClient(
            model=settings.llm_model,
            fallback_models=fallbacks,
            api_key=settings.openrouter_api_key,
            api_base=settings.openrouter_base_url,
            cache_path=settings.llm_cache_path,
            timeout_s=settings.llm_timeout_s,
            min_interval_s=3.2 if is_free else 0.0,
            config=llm_cfg,
        )
        console.print(
            f"[bold]Extracting triples via[/bold] {llm.models[0]} (fallbacks={len(fallbacks)})..."
        )
        if is_free and args.workers > 1:
            console.print(
                "[yellow]Warning: :free OpenRouter models cap at 20 RPM;"
                "forcing --workers 1.[/yellow]"
            )
            workers = 1
        else:
            workers = max(1, args.workers)

        extractions = extract_triples_batch(
            chunks=chunks,
            llm=llm,
            output_path=triples_path,
            max_tokens=args.max_tokens,
            max_workers=workers,
            pack_size=args.pack_size,
            max_consecutive_errors=args.max_consecutive_errors,
            on_progress=lambda i, n, cost: (
                console.print(f"  extracted {i}/{n} | total_cost=${cost:.4f}")
                if i % 100 == 0 or i == n
                else None
            ),
        )
        if args.extract_only:
            failed = sum(1 for r in extractions if r.error is not None)
            console.print(
                f"[green]Extraction checkpoint saved[/green]: {len(extractions)} "
                f"rows ({failed} errors)."
            )
            return 0
    else:
        extractions = load_raw_triples_jsonl(triples_path)
        console.print(f"Loaded {len(extractions)} raw chunk extractions from {triples_path}")

    failed_recs = [r for r in extractions if r.error is not None]
    if failed_recs:
        console.print(
            f"[red]Extraction errors[/red]: {len(failed_recs)}/{len(extractions)} chunks failed. "
            f"Sample error: {failed_recs[0].error}"
        )
    verified, rejected = verify_extractions(extractions, chunks_by_id)
    reject_path = triples_path.with_name("rejected_triples.jsonl")
    reject_path.write_text(
        "\n".join(json.dumps(r) for r in rejected) + ("\n" if rejected else ""),
        encoding="utf-8",
    )
    total_raw = len(verified) + len(rejected)
    pass_rate = (len(verified) / total_raw) if total_raw else 0.0
    console.print(
        f"[bold]Grounding Gate[/bold]: verified={len(verified)}, rejected={len(rejected)} "
        f"(pass_rate={pass_rate:.1%})"
    )

    if not args.sample:
        by_chunk: dict[str, list[tuple[str, str]]] = {}
        for v in verified:
            by_chunk.setdefault(v.source_chunk_id, []).append(
                (normalize_surface(v.subject), normalize_surface(v.object))
            )
        audit = audit_2wiki_recall(by_chunk, Path("data/processed/dev.jsonl"))
        if audit:
            console.print(f"[bold]2Wiki dev triple recall[/bold]: {audit}")

    dense = DenseEncoder(
        settings.dense_model,
        cache_dir=settings.fastembed_cache_dir,
        threads=settings.onnx_threads,
    )
    resolver = TwoStageEntityResolver(encoder=dense, similarity_threshold=args.sim_threshold)
    entities, edges, chunk_mentions = resolver.resolve(verified)
    console.print(
        f"[bold]Entity Resolution[/bold]: {len(entities)} canonical entities, "
        f"{len(edges)} provenance edges"
    )

    if args.load_neo4j:
        graph_store = Neo4jGraphStore.from_uri(
            uri=settings.neo4j_uri,
            user=settings.neo4j_user,
            password=settings.neo4j_password,
        )
        try:
            graph_store.verify_connectivity()
            if args.clear_neo4j:
                graph_store.clear_graph()
            graph_store.ensure_schema()
            graph_store.upsert_chunks(chunks)
            graph_store.upsert_entities(entities)
            graph_store.upsert_mentions(chunk_mentions)
            graph_store.upsert_edges(edges)
            stats = graph_store.audit_stats()
            console.print(f"[green]Neo4j stats[/green]: {stats}")
        finally:
            graph_store.close()

    if args.load_qdrant:
        sparse = SparseEncoder(
            settings.sparse_model,
            cache_dir=settings.fastembed_cache_dir,
            threads=settings.onnx_threads,
        )
        vec_store = QdrantVectorStore.from_url(
            url=settings.qdrant_url,
            collection_name=settings.qdrant_collection,
            dense_encoder=dense,
            sparse_encoder=sparse,
        )
        vec_store.upsert_chunks(chunks, batch_size=8)
        console.print(f"[green]Qdrant updated[/green]: {settings.qdrant_collection}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
