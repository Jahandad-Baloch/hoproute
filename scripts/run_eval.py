#!/usr/bin/env python3
"""Unified evaluation CLI for Phase 4-7 retrieval, v1.0 fixed, and v2.0 learned-router benchmarks.

Modes:
  - retrieval: Compare retrieval strategies on `dev` or frozen `test`.
  - e2e:       Run Closed-Book + retrieval strategies + GroundedGenerator (+ optional Judge).
  - kappa:     Compute Cohen's kappa on a human-labeled calibration JSONL file.

Flags:
  - --with-router: Include `learned_router` backed by MLflow `hoproute-router@champion`.
  - --strategies:  Comma-separated subset (e.g. `learned_router` or
  `vector_hybrid,hybrid_rerank,learned_router`).

Key entry points: `main()`.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn as mlflow_sklearn
from mlflow import MlflowClient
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
from hoproute.router import LearnedRouter
from hoproute.vector import CrossEncoderReranker, DenseEncoder, QdrantVectorStore, SparseEncoder


class RoutedRetriever:
    """BaseRetriever wrapper using a trained `LearnedRouter` to dispatch each query."""

    def __init__(
        self,
        router: LearnedRouter,
        routes: dict[RetrievalMode, BaseRetriever],
    ) -> None:
        self.router = router
        self.routes = routes
        self.route_counts: Counter[str] = Counter()

    @property
    def name(self) -> str:
        return "learned_router"

    def retrieve(self, query: str, top_k: int = 10) -> list[RetrievedChunk]:
        chosen_mode, _conf = self.router.predict(query)
        self.route_counts[str(chosen_mode)] += 1
        retriever = self.routes.get(chosen_mode) or self.routes[RetrievalMode.HYBRID]
        return retriever.retrieve(query, top_k=top_k)


def _load_router_artifact(
    tracking_uri: str,
    model_name: str,
    alias: str,
    fallback_path: Path,
) -> tuple[LearnedRouter, str, str]:
    try:
        mlflow.set_tracking_uri(tracking_uri)
        client = MlflowClient(tracking_uri=tracking_uri)
        mv = client.get_model_version_by_alias(model_name, alias)
        sk_model = mlflow_sklearn.load_model(f"models:/{model_name}@{alias}")  # type: ignore[no-untyped-call]
        return (
            LearnedRouter(sk_model, model_name=f"{model_name}@{alias}"),
            str(mv.run_id),
            str(mv.version),
        )
    except Exception as exc:
        if not fallback_path.exists():
            raise FileNotFoundError(
                f"Failed to load models:/{model_name}@{alias} "
                f"and fallback {fallback_path} is missing."
            ) from exc
        return LearnedRouter.load(fallback_path), "local", "pkl"


def _build_retrievers(
    settings: Any,
    rerank_candidates: int,
    routed_retriever: RoutedRetriever | None = None,
    routes_out: dict[RetrievalMode, BaseRetriever] | None = None,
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

    if routes_out is not None:
        routes_out.update(
            {
                RetrievalMode.VECTOR_HYBRID: vec_base,
                RetrievalMode.GRAPH: graph_ret,
                RetrievalMode.HYBRID_FAST: hybrid_no_rerank,
                RetrievalMode.HYBRID: hybrid_rerank,
            }
        )

    retrievers: dict[str, BaseRetriever] = {
        "vector_hybrid": vec_rerank,
        "graph_only": graph_ret,
        "hybrid": hybrid_no_rerank,
        "hybrid_rerank": hybrid_rerank,
    }
    if routed_retriever is not None:
        retrievers["learned_router"] = routed_retriever

    return retrievers, graph_store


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
    parser = argparse.ArgumentParser(description="HopRoute Phase 4-7 Evaluation Harness")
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
        "--with-router", action="store_true", help="Evaluate MLflow @champion router"
    )
    parser.add_argument("--router-name", type=str, default="hoproute-router")
    parser.add_argument("--router-alias", type=str, default="champion")
    parser.add_argument(
        "--router-path", type=Path, default=Path("models/router/champion_router.pkl")
    )
    parser.add_argument(
        "--strategies",
        type=str,
        default=None,
        help="Comma-separated strategy subset (e.g. learned_router or "
        "hybrid_rerank,learned_router)",
    )
    parser.add_argument(
        "--exp-suffix",
        type=str,
        default=None,
        help="Optional MLflow experiment suffix (e.g. v2)",
    )
    parser.add_argument("--skip-closed-book", action="store_true")
    parser.add_argument("--export-calibration", action="store_true")
    parser.add_argument(
        "--calibration-file",
        type=Path,
        default=Path("data/processed/judge_calibration_100.jsonl"),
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
    exp_suffix = args.exp_suffix or ("v2" if args.with_router else "v1")
    mlflow.set_experiment(f"{settings.mlflow_experiment_name}-{exp_suffix}")

    routed_ret: RoutedRetriever | None = None
    router_run_id = ""
    router_version = ""
    route_map: dict[RetrievalMode, BaseRetriever] = {}
    if args.with_router:
        learned_router, router_run_id, router_version = _load_router_artifact(
            settings.mlflow_tracking_uri,
            args.router_name,
            args.router_alias,
            args.router_path,
        )
        routed_ret = RoutedRetriever(learned_router, route_map)
        console.print(
            f"[bold]Loaded router[/bold]: {args.router_name}@{args.router_alias} "
            f"(version={router_version}, run_id={router_run_id[:8]})"
        )

    all_retrievers, graph_store = _build_retrievers(
        settings,
        rerank_candidates=args.rerank_candidates,
        routed_retriever=routed_ret,
        routes_out=route_map,
    )

    if args.strategies:
        wanted = [s.strip() for s in args.strategies.split(",") if s.strip()]
        unknown = [s for s in wanted if s not in all_retrievers]
        if unknown:
            parser.error(f"Unknown strategies: {unknown}. Available: {list(all_retrievers)}")
        retrievers = {s: all_retrievers[s] for s in wanted}
    else:
        retrievers = all_retrievers

    gen_llm = _make_llm(settings) if args.mode == "e2e" else None
    judge: DecisionFaithfulnessJudge | FaithfulnessJudge | None = None
    if args.mode == "e2e" and args.with_judge:
        if "decision" in args.judge_model.lower():
            judge = DecisionFaithfulnessJudge(
                model=args.judge_model,
                api_key=settings.openrouter_api_key,
                api_base=settings.openrouter_base_url,
                cache_path=settings.llm_cache_path,
            )
        else:
            judge = FaithfulnessJudge(_make_llm(settings, model_override=args.judge_model))

    try:
        table = Table(
            title=f"HopRoute {args.mode.upper()} Benchmark ({args.split}, "
            f"{exp_suffix}, n={len(questions)})"
        )
        cols = ["Strategy", "Recall@10", "Full-Support@10", "MRR@10", "p95 (ms)"]
        if args.mode == "e2e":
            cols.extend(["EM", "F1", "CitePrec", "Faithful", "Cost ($)"])
        for c in cols:
            table.add_column(c, justify="right" if c != "Strategy" else "left")

        run_closed_book = (
            args.mode == "e2e"
            and gen_llm is not None
            and not args.skip_closed_book
            and args.strategies is None
        )
        if run_closed_book and gen_llm is not None:
            cb = ClosedBookBaseline(gen_llm)
            cb_ems, cb_f1s, cb_lats = [], [], []
            cb_cost = 0.0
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

        baseline_records = None
        calibration_dump: list[dict[str, Any]] = []
        for strat_name, retriever in retrievers.items():
            if questions:
                retriever.retrieve(questions[0].question, top_k=10)
            if isinstance(retriever, RoutedRetriever):
                retriever.route_counts.clear()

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
            if baseline_records is None:
                baseline_records = records
                ci_vs_base: list[dict[str, Any]] = []
            else:
                ci_vs_base = [
                    paired_bootstrap_ci(
                        [r.metrics["full_support_recall@10"] for r in baseline_records],
                        [r.metrics["full_support_recall@10"] for r in records],
                        metric_name="full_support_recall@10",
                    ).as_dict()
                ]

            metrics_to_log: dict[str, float] = {
                _sanitize_mlflow_metric_name(k): float(v) for k, v in summary["overall"].items()
            }
            for bucket, bm in summary["by_hop"].items():
                for k, v in bm.items():
                    metrics_to_log[_sanitize_mlflow_metric_name(f"hop_{bucket}__{k}")] = float(v)

            router_stats: dict[str, Any] = {}
            if isinstance(retriever, RoutedRetriever) and questions:
                n_q = len(questions)
                vec_cnt = retriever.route_counts.get(str(RetrievalMode.VECTOR_HYBRID), 0)
                graph_cnt = retriever.route_counts.get(str(RetrievalMode.GRAPH), 0)
                hybrid_fast_cnt = retriever.route_counts.get(str(RetrievalMode.HYBRID_FAST), 0)
                hyb_cnt = retriever.route_counts.get(str(RetrievalMode.HYBRID), 0)
                skip_rate = vec_cnt / n_q
                metrics_to_log["router_graph_skip_rate"] = skip_rate
                metrics_to_log["router_rerank_skip_rate"] = (vec_cnt + hybrid_fast_cnt) / n_q
                metrics_to_log["router_pct_vector"] = vec_cnt / n_q
                metrics_to_log["router_pct_hybrid_fast"] = hybrid_fast_cnt / n_q
                metrics_to_log["router_pct_graph"] = graph_cnt / n_q
                metrics_to_log["router_pct_hybrid"] = hyb_cnt / n_q
                router_stats = {
                    "route_counts": dict(retriever.route_counts),
                    "graph_skip_rate": skip_rate,
                    "rerank_skip_rate": (vec_cnt + hybrid_fast_cnt) / n_q,
                    "router_version": router_version,
                    "router_mlflow_run_id": router_run_id,
                }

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
                        if (
                            args.export_calibration
                            and strat_name == "hybrid_rerank"
                            and len(calibration_dump) < 100
                        ):
                            calibration_dump.append(
                                {
                                    "id": q.id,
                                    "question": q.question,
                                    "answer": out.answer,
                                    "gold_answer": q.answer,
                                    "judge_faithful": verdict.faithful,
                                    "judge_faithful_prob": verdict.faithful_prob,
                                    "human_faithful": None,
                                    "context_preview": [
                                        f"[{c.chunk_id}] {c.title}: {c.text}" for c in hits[:10]
                                    ],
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
                        "router_version": (
                            router_version if strat_name == "learned_router" else "none"
                        ),
                        "router_mlflow_run_id": (
                            router_run_id if strat_name == "learned_router" else "none"
                        ),
                    }
                )
                mlflow.log_metrics(metrics_to_log)
                mlflow.log_dict(
                    {"summary": summary, "bootstrap_vs_first": ci_vs_base, "router": router_stats},
                    "eval.json",
                )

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

        if calibration_dump and not args.calibration_file.exists():
            args.calibration_file.write_text(
                "\n".join(json.dumps(r) for r in calibration_dump) + "\n", encoding="utf-8"
            )
            console.print(
                f"Exported {len(calibration_dump)} judge samples to {args.calibration_file}"
            )

        console.print(table)
        if routed_ret is not None and routed_ret.route_counts:
            n_q = len(questions)
            vec_pct = routed_ret.route_counts.get(str(RetrievalMode.VECTOR_HYBRID), 0) / max(1, n_q)
            console.print(
                f"[bold]Router distribution[/bold]: {dict(routed_ret.route_counts)} "
                f"(graph_skip_rate={vec_pct:.1%})"
            )
    finally:
        graph_store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
