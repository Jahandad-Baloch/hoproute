#!/usr/bin/env python3
"""Analyze real HopRoute failure cases and generate `docs/failure_analysis.md`.

Evaluates `learned_router` over `test.jsonl` (or `dev.jsonl`), reuses cached OpenRouter
generation/judge outputs from `.cache/litellm_cache.sqlite` at zero extra API cost,
classifies failures into 6 taxonomy buckets, and writes a structured Markdown report.

Key entry points: `main()`, `classify_failure()`.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.progress import track
from rich.table import Table

from hoproute.contracts.config import get_settings
from hoproute.contracts.schemas import NormalizedQuestion, RetrievalMode, RetrievedChunk
from hoproute.eval.ablation import load_questions_jsonl
from hoproute.eval.answer_metrics import exact_match, token_f1
from hoproute.eval.judge import DecisionFaithfulnessJudge
from hoproute.eval.metrics import full_support_recall_at_k
from hoproute.generation.llm_client import LLMClient, LLMRequestConfig
from hoproute.generation.synthesizer import GroundedGenerator
from hoproute.graph.neo4j_store import Neo4jGraphStore
from hoproute.retrieval import BaseRetriever, GraphRetriever, HybridRetriever, VectorRetriever
from hoproute.router import LearnedRouter
from hoproute.vector import CrossEncoderReranker, DenseEncoder, QdrantVectorStore, SparseEncoder


def classify_failure(
    routed_full_support: float,
    always_hybrid_full_support: float,
    em: float,
    f1: float,
    abstained: bool,
    citation_passed: bool,
    faithful: int,
) -> str | None:
    """Assign primary failure taxonomy bucket, or None if query passed cleanly."""
    if not citation_passed:
        return "Citation Violation"
    if routed_full_support < 1.0:
        if always_hybrid_full_support >= 1.0:
            return "Router Misroute"
        return "Retrieval Gap (Multi-Hop / Bridge)"
    if faithful == 0:
        return "Faithfulness / Hallucination"
    if abstained or f1 < 0.50:
        return "Abstention / Synthesis Miss"
    if em < 1.0:
        return "Strict EM / Formatting Mismatch"
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Export structured failure analysis to Markdown.")
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-examples", type=int, default=50)
    parser.add_argument("--output", type=Path, default=Path("docs/failure_analysis.md"))
    parser.add_argument(
        "--router-path", type=Path, default=Path("models/router/champion_router.pkl")
    )
    args = parser.parse_args()

    console = Console()
    settings = get_settings()
    questions: list[NormalizedQuestion] = load_questions_jsonl(
        Path(f"data/processed/{args.split}.jsonl")
    )
    if args.limit is not None:
        questions = questions[: args.limit]

    router = LearnedRouter.load(args.router_path)

    dense = DenseEncoder(
        settings.dense_model,
        cache_dir=settings.fastembed_cache_dir,
        threads=settings.onnx_threads,
    )
    sparse = SparseEncoder(
        settings.sparse_model,
        cache_dir=settings.fastembed_cache_dir,
        threads=settings.onnx_threads,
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
        uri=settings.neo4j_uri,
        user=settings.neo4j_user,
        password=settings.neo4j_password,
    )

    vec_base = VectorRetriever(vec_store, mode=RetrievalMode.VECTOR_HYBRID, rerank=False)
    graph_ret = GraphRetriever(graph_store, encoder=dense, max_hops=2)
    hybrid_rerank = HybridRetriever(vec_base, graph_ret, reranker=reranker, rerank_candidates=15)
    route_map: dict[RetrievalMode, BaseRetriever] = {
        RetrievalMode.VECTOR_HYBRID: vec_base,
        RetrievalMode.GRAPH: graph_ret,
        RetrievalMode.HYBRID: hybrid_rerank,
    }

    llm = LLMClient(
        model=settings.llm_model,
        api_key=settings.openrouter_api_key,
        api_base=settings.openrouter_base_url,
        cache_path=settings.llm_cache_path,
        config=LLMRequestConfig(
            reasoning_effort=settings.llm_reasoning_effort,
            provider_sort=settings.llm_provider_sort,
            require_parameters=settings.llm_require_parameters,
            openrouter_cache=settings.openrouter_cache,
        ),
    )
    gen = GroundedGenerator(llm)
    judge = DecisionFaithfulnessJudge(
        model="nvidia/nemotron-3.5-decision-8b",
        api_key=settings.openrouter_api_key,
        api_base=settings.openrouter_base_url,
        cache_path=settings.llm_cache_path,
    )

    bucket_counts: Counter[str] = Counter()
    examples_by_bucket: dict[str, list[dict[str, Any]]] = {}

    try:
        for q in track(questions, description=f"Auditing {args.split} failures"):
            chosen_mode, conf = router.predict(q.question)
            retriever = route_map.get(chosen_mode, hybrid_rerank)
            hits: list[RetrievedChunk] = retriever.retrieve(q.question, top_k=10)
            routed_cids = [c.chunk_id for c in hits]
            routed_fs = full_support_recall_at_k(routed_cids, q.gold_chunk_ids, k=10)

            always_fs = routed_fs
            if routed_fs < 1.0 and chosen_mode != RetrievalMode.HYBRID:
                hyb_hits = hybrid_rerank.retrieve(q.question, top_k=10)
                always_fs = full_support_recall_at_k(
                    [c.chunk_id for c in hyb_hits], q.gold_chunk_ids, k=10
                )

            out = gen.generate(q.question, hits)
            verdict = judge.evaluate(q.question, out.answer, hits)
            em = exact_match(out.answer, q.answer, q.answer_aliases)
            f1 = token_f1(out.answer, q.answer, q.answer_aliases)

            bucket = classify_failure(
                routed_full_support=routed_fs,
                always_hybrid_full_support=always_fs,
                em=em,
                f1=f1,
                abstained=out.abstained,
                citation_passed=out.citation_check.passed,
                faithful=verdict.faithful,
            )
            if bucket is None:
                continue

            bucket_counts[bucket] += 1
            examples_by_bucket.setdefault(bucket, []).append(
                {
                    "id": q.id,
                    "dataset": q.dataset,
                    "hop_count": q.hop_count,
                    "route": str(chosen_mode),
                    "router_conf": round(conf, 3),
                    "question": q.question,
                    "gold_answer": q.answer,
                    "pred_answer": out.answer,
                    "f1": round(f1, 3),
                    "faithful_prob": round(verdict.faithful_prob, 3),
                    "cite_ok": out.citation_check.passed,
                    "missing_gold_chunks": sorted(set(q.gold_chunk_ids) - set(routed_cids)),
                }
            )
    finally:
        graph_store.close()

    total_q = len(questions)
    lines = [
        f"# HopRoute Failure Analysis (`{args.split}`, `n = {total_q}`)",
        "",
        "Generated via `scripts/export_failures.py` over the `learned_router` "
        "(`@champion` v1) pipeline.",
        "",
        "## 1. Failure Taxonomy Distribution",
        "",
        "| Failure Category | Count | Share of Split | Root Cause & Mitigation |",
        "| :--- | :---: | :---: | :--- |",
    ]
    mitigations = {
        "Router Misroute": (
            "Surface query features routed to `vector_hybrid`/`graph`, missing bridges "
            "`hybrid_rerank` recovered. "
            "Mitigation: replace `graph_only` branch with unreranked `hybrid` (`205 ms`) or "
            "add score-margin cascade."
        ),
        "Retrieval Gap (Multi-Hop / Bridge)": (
            "Even `always-hybrid_rerank` missed >=1 gold paragraph "
            "(predominantly 3-4 hop `MuSiQue` chains). "
            "Mitigation: iterative hop expansion / query "
            "decomposition for 3+ hop queries."
        ),
        "Faithfulness / Hallucination": (
            "All gold chunks retrieved, but Decision Judge flagged "
            "unsupported claim (`faithful=0`). "
            "Mitigation: tighten abstention threshold or cross-check "
            "against `human_faithful` calibration."
        ),
        "Abstention / Synthesis Miss": (
            "All gold chunks present in top-10, yet generator abstained or scored "
            "`Token F1 < 0.50`."
        ),
        "Citation Violation": (
            "Answer omitted brackets or cited an ID outside the retrieved context pool."
        ),
        "Strict EM / Formatting Mismatch": (
            "Semantic match (`F1 >= 0.50`, `faithful=1`), differing only in "
            "punctuation/aliases vs. gold span."
        ),
    }

    term_table = Table(title=f"Failure Taxonomy ({args.split}, n={total_q})")
    term_table.add_column("Category")
    term_table.add_column("Count", justify="right")
    term_table.add_column("Share", justify="right")

    for bucket, cnt in bucket_counts.most_common():
        pct = cnt / max(1, total_q)
        lines.append(f"| **{bucket}** | {cnt} | {pct:.1%} | {mitigations.get(bucket, '')} |")
        term_table.add_row(bucket, str(cnt), f"{pct:.1%}")

    lines.extend(["", f"## 2. Sample Failure Cases (Up to {args.max_examples} Annotated Rows)", ""])
    written = 0
    for bucket, _ in bucket_counts.most_common():
        if written >= args.max_examples:
            break
        lines.append(f"### {bucket}")
        lines.append("")
        per_bucket_cap = max(3, args.max_examples // max(1, len(bucket_counts)))
        for ex in examples_by_bucket[bucket][:per_bucket_cap]:
            if written >= args.max_examples:
                break
            written += 1
            lines.extend(
                [
                    f"- **`{ex['id']}`** (`{ex['dataset']}`, `{ex['hop_count']}-hop`, "
                    f"route=`{ex['route']}` p={ex['router_conf']}, F1={ex['f1']}, "
                    f"faith_p={ex['faithful_prob']}, cite_ok={ex['cite_ok']})",
                    f"  - **Q:** {ex['question']}",
                    f"  - **Gold:** `{ex['gold_answer']}` | **Pred:** `{ex['pred_answer']}`",
                    f"  - **Missing Gold Chunks:** `{ex['missing_gold_chunks']}`",
                ]
            )
        lines.append("")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    console.print(term_table)
    console.print(f"[green]Wrote {written} annotated failure examples to {args.output}[/green]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
