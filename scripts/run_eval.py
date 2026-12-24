#!/usr/bin/env python3
"""Unified evaluation CLI for Phase 4 Graph/Hybrid retrieval and Phase 5 v1.0 E2E benchmarks.

Modes:
  - retrieval: Compare Vector-Hybrid, Graph-Only, Hybrid, Hybrid+Rerank on `dev` (or frozen `test`).
  - e2e:       Run Closed-Book + retrieval strategies + GroundedGenerator (+ optional Judge).
  - kappa:     Compute Cohen's kappa on a human-labeled calibration JSONL file.

Key entry points: `main()`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import mlflow
from rich.console import Console
from rich.table import Table

from hoproute.contracts.config import get_settings
from hoproute.contracts.schemas import RetrievalMode, RetrievedChunk
from hoproute.eval.ablation import _sanitize_mlflow_metric_name, load_questions_jsonl
from hoproute.eval.answer_metrics import cohens_kappa, exact_match, token_f1
from hoproute.eval.judge import DecisionFaithfulnessJudge, FaithfulnessJudge
from hoproute.eval.metrics import evaluate_retrieval_batch, paired_bootstrap_ci
from hoproute.generation.llm_client import LLMClient, LLMRequestConfig
from hoproute.generation.synthesizer import ClosedBookBaseline, GroundedGenerator
from hoproute.graph.neo4j_store import Neo4jGraphStore
from hoproute.retrieval import BaseRetriever, GraphRetriever, HybridRetriever, VectorRetriever
from hoproute.vector import CrossEncoderReranker, DenseEncoder, QdrantVectorStore, SparseEncoder


def _build_retrievers(
    settings: Any,
    rerank_candidates: int,
) -> tuple[dict[str, BaseRetriever], Neo4jGraphStore]:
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
    graph_store.verify_connectivity()

    vec_base = VectorRetriever(vec_store, mode=RetrievalMode.VECTOR_HYBRID, rerank=False)
    vec_rerank = VectorRetriever(
        vec_store,
        mode=RetrievalMode.VECTOR_HYBRID,
        rerank=True,
        rerank_candidates=rerank_candidates,
    )
    graph_ret = GraphRetriever(graph_store, encoder=dense, max_hops=2)
    hybrid_no_rerank = HybridRetriever(vec_base, graph_ret, reranker=None)
    hybrid_rerank = HybridRetriever(
        vec_base, graph_ret, reranker=reranker, rerank_candidates=rerank_candidates
    )

    return {
        "vector_hybrid": vec_rerank,
        "graph_only": graph_ret,
        "hybrid": hybrid_no_rerank,
        "hybrid_rerank": hybrid_rerank,
    }, graph_store


def _make_llm(settings: Any, model_override: str | None = None) -> LLMClient:
    fallbacks = [m.strip() for m in settings.llm_fallback_models.split(",") if m.strip()]
    cfg = LLMRequestConfig(
        reasoning_effort=settings.llm_reasoning_effort,
        provider_sort=settings.llm_provider_sort,
        require_parameters=settings.llm_require_parameters,
        zdr=settings.llm_zdr,
        openrouter_cache=settings.openrouter_cache,
        openrouter_cache_ttl=settings.openrouter_cache_ttl,
    )
    return LLMClient(
        model=model_override or settings.llm_model,
        fallback_models=fallbacks if not model_override else [],
        api_key=settings.openrouter_api_key,
        api_base=settings.openrouter_base_url,
        cache_path=settings.llm_cache_path,
        timeout_s=settings.llm_timeout_s,
        config=cfg,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="HopRoute Phase 4-5 Evaluation Harness")
    parser.add_argument("--mode", choices=["retrieval", "e2e", "kappa"], required=True)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument(
        "--confirm-frozen-test",
        action="store_true",
        help="Required guard before evaluating frozen test.jsonl",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--rerank-candidates", type=int, default=15)
    parser.add_argument("--with-judge", action="store_true", help="Run FaithfulnessJudge")
    parser.add_argument("--judge-model", type=str, default="nvidia/nemotron-3.5-decision-8b")

    parser.add_argument(
        "--calibration-file",
        type=Path,
        default=Path("data/processed/judge_calibration_100.jsonl"),
    )
    parser.add_argument(
        "--export-calibration",
        action="store_true",
        help="Write/overwrite --calibration-file even on --limit pilot runs.",
    )

    args = parser.parse_args()

    console = Console()
    settings = get_settings()

    if args.mode == "kappa":
        rows = [json.loads(ln) for ln in args.calibration_file.open(encoding="utf-8") if ln.strip()]
        human_labels = [int(r["human_faithful"]) for r in rows]
        judge_labels = [int(r["judge_faithful"]) for r in rows]
        k_val = cohens_kappa(human_labels, judge_labels)
        console.print(f"[bold]Cohen's kappa (n={len(rows)})[/bold]: {k_val:.4f}")
        return 0

    if args.split == "test" and not args.confirm_frozen_test:
        parser.error("Refusing to evaluate frozen test.jsonl without --confirm-frozen-test.")

    questions = load_questions_jsonl(Path(f"data/processed/{args.split}.jsonl"))
    if args.limit is not None:
        questions = questions[: args.limit]

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(f"{settings.mlflow_experiment_name}-v1")

    retrievers, graph_store = _build_retrievers(settings, rerank_candidates=args.rerank_candidates)
    gen_llm = _make_llm(settings) if args.mode == "e2e" else None
    judge: DecisionFaithfulnessJudge | FaithfulnessJudge | None = None
    if args.mode == "e2e" and args.with_judge:
        if "decision" in args.judge_model.lower():
            judge = DecisionFaithfulnessJudge(
                model=args.judge_model,
                api_key=settings.openrouter_api_key,
                api_base=settings.openrouter_base_url,
                cache_path=settings.llm_cache_path,
                faithful_threshold=0.8,
                relevant_threshold=0.8,
                timeout_s=settings.llm_timeout_s,
            )
        else:
            judge = FaithfulnessJudge(_make_llm(settings, model_override=args.judge_model))
    else:
        judge = None

    try:
        table = Table(
            title=f"HopRoute {args.mode.upper()} Benchmark ({args.split}, n={len(questions)})"
        )
        cols = ["Strategy", "Recall@10", "Full-Support@10", "MRR@10", "p95 (ms)"]
        if args.mode == "e2e":
            cols.extend(["EM", "F1", "CitePrec", "Faithful", "Cost ($)"])
        for c in cols:
            table.add_column(c, justify="right" if c != "Strategy" else "left")

        baseline_records = None
        if args.mode == "e2e" and gen_llm is not None:
            cb = ClosedBookBaseline(gen_llm)
            cb_ems, cb_f1s = [], []
            cb_cost = 0.0
            cb_lats: list[float] = []
            for q in questions:
                t0 = time.perf_counter()
                out = cb.generate(q.question)
                cb_lats.append((time.perf_counter() - t0) * 1000.0)
                cb_ems.append(exact_match(out.answer, q.answer, q.answer_aliases))
                cb_f1s.append(token_f1(out.answer, q.answer, q.answer_aliases))
                cb_cost += out.cost_usd
            p95_cb = sorted(cb_lats)[int(0.95 * (len(cb_lats) - 1))] if cb_lats else 0.0
            table.add_row(
                "closed_book",
                "—",
                "—",
                "—",
                f"{p95_cb:.1f}",
                f"{sum(cb_ems) / len(cb_ems):.4f}",
                f"{sum(cb_f1s) / len(cb_f1s):.4f}",
                "—",
                "—",
                f"${cb_cost:.4f}",
            )

        calibration_dump: list[dict[str, Any]] = []
        for strat_name, retriever in retrievers.items():
            # 1 untimed warmup
            if questions:
                retriever.retrieve(questions[0].question, top_k=10)

            retrieved_map: dict[str, list[RetrievedChunk]] = {}
            latencies: dict[str, float] = {}
            for q in questions:
                t0 = time.perf_counter()
                hits = retriever.retrieve(q.question, top_k=10)
                latencies[q.id] = (time.perf_counter() - t0) * 1000.0
                retrieved_map[q.id] = hits

            records, summary = evaluate_retrieval_batch(
                questions, retrieved_map, latencies, ks=(5, 10)
            )
            if strat_name == "vector_hybrid":
                baseline_records = records
                ci_vs_vec: list[dict[str, Any]] = []
            elif baseline_records is not None:
                ci_vs_vec = [
                    paired_bootstrap_ci(
                        [r.metrics["full_support_recall@10"] for r in baseline_records],
                        [r.metrics["full_support_recall@10"] for r in records],
                        metric_name="full_support_recall@10",
                    ).as_dict()
                ]
            else:
                ci_vs_vec = []

            metrics_to_log: dict[str, float] = {
                _sanitize_mlflow_metric_name(k): float(v) for k, v in summary["overall"].items()
            }
            for bucket, bm in summary["by_hop"].items():
                for k, v in bm.items():
                    metrics_to_log[_sanitize_mlflow_metric_name(f"hop_{bucket}__{k}")] = float(v)

            em_avg = f1_avg = cite_avg = faith_avg = tot_cost = 0.0
            if args.mode == "e2e" and gen_llm is not None:
                gen = GroundedGenerator(gen_llm)
                ems, f1s, cites, faiths = [], [], [], []
                for q in questions:
                    hits = retrieved_map[q.id]
                    out = gen.generate(q.question, hits)
                    ems.append(exact_match(out.answer, q.answer, q.answer_aliases))
                    f1s.append(token_f1(out.answer, q.answer, q.answer_aliases))
                    cites.append(out.citation_check.citation_precision)
                    tot_cost += out.cost_usd
                    if judge is not None:
                        verdict = judge.evaluate(q.question, out.answer, hits)
                        faiths.append(float(verdict.faithful))
                        tot_cost += verdict.cost_usd
                        if strat_name == "hybrid_rerank" and len(calibration_dump) < 100:
                            calibration_dump.append(
                                {
                                    "id": q.id,
                                    "question": q.question,
                                    "answer": out.answer,
                                    "gold_answer": q.answer,
                                    "judge_faithful": verdict.faithful,
                                    "judge_faithful_prob": verdict.faithful_prob,
                                    "human_faithful": None,
                                }
                            )

                em_avg = sum(ems) / len(ems)
                f1_avg = sum(f1s) / len(f1s)
                cite_avg = sum(cites) / len(cites)
                faith_avg = (sum(faiths) / len(faiths)) if faiths else 0.0
                metrics_to_log.update(
                    {
                        "answer_em": em_avg,
                        "answer_f1": f1_avg,
                        "citation_precision": cite_avg,
                        "faithfulness": faith_avg,
                        "total_cost_usd": tot_cost,
                    }
                )

            with mlflow.start_run(run_name=f"{args.split}__{args.mode}__{strat_name}"):
                mlflow.log_params(
                    {
                        "split": args.split,
                        "mode": args.mode,
                        "strategy": strat_name,
                        "n_questions": len(questions),
                        "rerank_candidates": args.rerank_candidates,
                        "dense_model": settings.dense_model,
                        "sparse_model": settings.sparse_model,
                        "reranker_model": settings.reranker_model,
                        "llm_model": settings.llm_model if args.mode == "e2e" else "none",
                    }
                )
                mlflow.log_metrics(metrics_to_log)
                mlflow.log_dict({"summary": summary, "bootstrap_vs_vector": ci_vs_vec}, "eval.json")

            ov = summary["overall"]
            row = [
                strat_name,
                f"{ov['recall@10']:.4f}",
                f"{ov['full_support_recall@10']:.4f}",
                f"{ov['mrr@10']:.4f}",
                f"{ov['latency_p95_ms']:.1f}",
            ]
            if args.mode == "e2e":
                row.extend(
                    [
                        f"{em_avg:.4f}",
                        f"{f1_avg:.4f}",
                        f"{cite_avg:.4f}",
                        f"{faith_avg:.4f}" if judge else "—",
                        f"${tot_cost:.4f}",
                    ]
                )
            table.add_row(*row)

        should_export_calibration = bool(calibration_dump) and (
            args.export_calibration
            or (
                args.limit is None
                and len(calibration_dump) >= 100
                and not args.calibration_file.exists()
            )
        )
        if should_export_calibration:
            args.calibration_file.parent.mkdir(parents=True, exist_ok=True)
            args.calibration_file.write_text(
                "\n".join(json.dumps(r) for r in calibration_dump) + "\n", encoding="utf-8"
            )
            console.print(
                f"Exported {len(calibration_dump)} judge samples to {args.calibration_file}"
            )

        console.print(table)
    finally:
        graph_store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
