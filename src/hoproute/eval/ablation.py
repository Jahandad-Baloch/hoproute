"""Vector retrieval ablation harness comparing dense, sparse, RRF, and reranked configs in MLflow.

Runs standardized `AblationConfig` sweeps, computes paired bootstrap confidence intervals
against `dense_only`, and logs parameters, metrics, and Markdown/JSON summaries to MLflow.

Key entry points: `AblationConfig`, `DEFAULT_VECTOR_ABLATIONS`, `run_vector_ablation()`,
`load_chunks_jsonl()`, `load_questions_jsonl()`.
"""

from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow as mlflow

from hoproute.contracts.schemas import (
    CorpusChunk,
    NormalizedQuestion,
    RetrievalMode,
    RetrievedChunk,
)
from hoproute.eval.metrics import QueryEvalRecord, evaluate_retrieval_batch, paired_bootstrap_ci
from hoproute.vector.qdrant_store import QdrantVectorStore


@dataclass(frozen=True, slots=True)
class AblationConfig:
    name: str
    mode: RetrievalMode
    rerank: bool
    top_k: int = 10
    prefetch_k: int = 30
    rerank_candidates: int = 25


DEFAULT_VECTOR_ABLATIONS: tuple[AblationConfig, ...] = (
    AblationConfig(name="dense_only", mode=RetrievalMode.VECTOR_DENSE, rerank=False),
    AblationConfig(name="sparse_only", mode=RetrievalMode.VECTOR_SPARSE, rerank=False),
    AblationConfig(name="hybrid_rrf", mode=RetrievalMode.VECTOR_HYBRID, rerank=False),
    AblationConfig(name="hybrid_rrf_rerank", mode=RetrievalMode.VECTOR_HYBRID, rerank=True),
)


def load_chunks_jsonl(path: Path) -> list[CorpusChunk]:
    with path.open(encoding="utf-8") as f:
        return [CorpusChunk.model_validate_json(line) for line in f if line.strip()]


def load_questions_jsonl(path: Path) -> list[NormalizedQuestion]:
    with path.open(encoding="utf-8") as f:
        return [NormalizedQuestion.model_validate_json(line) for line in f if line.strip()]


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


def _sanitize_mlflow_metric_name(name: str) -> str:
    return name.replace("@", "_at_")


def _flatten_metrics(summary: dict[str, Any]) -> dict[str, float]:
    flat: dict[str, float] = {}
    for k, v in summary["overall"].items():
        flat[_sanitize_mlflow_metric_name(k)] = float(v)
    for bucket, metrics in summary["by_hop"].items():
        for k, v in metrics.items():
            flat[_sanitize_mlflow_metric_name(f"hop_{bucket}__{k}")] = float(v)
    return flat


def _format_markdown_table(rows: list[dict[str, Any]]) -> str:
    headers = [
        "Config",
        "Recall@10",
        "Full-Support@10",
        "MRR@10",
        "nDCG@10",
        "p95 (ms)",
        "MLflow Run ID",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        ov = r["summary"]["overall"]
        lines.append(
            f"| {r['config']} | "
            f"{ov.get('recall@10', 0.0):.4f} | "
            f"{ov.get('full_support_recall@10', 0.0):.4f} | "
            f"{ov.get('mrr@10', 0.0):.4f} | "
            f"{ov.get('ndcg@10', 0.0):.4f} | "
            f"{ov.get('latency_p95_ms', 0.0):.1f} | "
            f"`{r['run_id'][:8]}` |"
        )
    return "\n".join(lines)


def run_vector_ablation(
    store: QdrantVectorStore,
    questions: list[NormalizedQuestion],
    split_name: str,
    experiment_name: str,
    warmup: bool = True,
    tracking_uri: str | None = None,
    configs: tuple[AblationConfig, ...] = DEFAULT_VECTOR_ABLATIONS,
    ks: tuple[int, ...] = (5, 10),
) -> list[dict[str, Any]]:
    """Run vector retrieval ablations, compute bootstrap CIs vs dense_only, and log to MLflow."""
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    git_sha = _git_sha()
    all_results: list[dict[str, Any]] = []
    baseline_records: list[QueryEvalRecord] | None = None

    for cfg in configs:
        retrieved: dict[str, list[RetrievedChunk]] = {}
        latencies: dict[str, float] = {}

        if warmup and questions:
            store.search(
                query=questions[0].question,
                top_k=cfg.top_k,
                mode=cfg.mode,
                prefetch_k=cfg.prefetch_k,
                rerank=cfg.rerank,
                rerank_candidates=cfg.rerank_candidates,
            )

        for q in questions:
            t0 = time.perf_counter()
            hits = store.search(
                query=q.question,
                top_k=cfg.top_k,
                mode=cfg.mode,
                prefetch_k=cfg.prefetch_k,
                rerank=cfg.rerank,
                rerank_candidates=cfg.rerank_candidates,
            )
            latencies[q.id] = (time.perf_counter() - t0) * 1000.0
            retrieved[q.id] = hits

        records, summary = evaluate_retrieval_batch(
            questions=questions,
            retrieved_per_question=retrieved,
            latencies_ms=latencies,
            ks=ks,
        )

        if cfg.name == "dense_only" or baseline_records is None:
            baseline_records = records
            comparisons: list[dict[str, float | int | str]] = []
        elif not baseline_records or not records or not ks:
            comparisons = []
        else:
            ci_k = 10 if 10 in ks else max(ks)
            ci_metrics = (
                f"recall@{ci_k}",
                f"full_support_recall@{ci_k}",
                f"ndcg@{ci_k}",
            )
            comparisons = [
                paired_bootstrap_ci(
                    [r.metrics[m] for r in baseline_records],
                    [r.metrics[m] for r in records],
                    metric_name=m,
                ).as_dict()
                for m in ci_metrics
                if m in baseline_records[0].metrics and m in records[0].metrics
            ]

        run_name = f"{split_name}__{cfg.name}"
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params(
                {
                    "split": split_name,
                    "config_name": cfg.name,
                    "retrieval_mode": str(cfg.mode),
                    "rerank": cfg.rerank,
                    "top_k": cfg.top_k,
                    "prefetch_k": cfg.prefetch_k,
                    "rerank_candidates": cfg.rerank_candidates,
                    "dense_model": store.dense_encoder.model_name,
                    "sparse_model": store.sparse_encoder.model_name,
                    "reranker_model": store.reranker.model_name if store.reranker else "none",
                    "collection": store.collection_name,
                    "git_sha": git_sha,
                    "n_questions": len(questions),
                }
            )
            mlflow.log_metrics(_flatten_metrics(summary))
            mlflow.log_dict(
                {"summary": summary, "bootstrap_vs_dense": comparisons},
                "ablation_metrics.json",
            )
            run_id = str(run.info.run_id)

        all_results.append(
            {
                "config": cfg.name,
                "run_id": run_id,
                "summary": summary,
                "bootstrap_vs_dense": comparisons,
            }
        )

    md_table = _format_markdown_table(all_results)
    with mlflow.start_run(run_name=f"{split_name}__summary"):
        mlflow.log_text(md_table, "comparison_table.md")
        mlflow.log_dict({"results": all_results}, "comparison_all.json")

    return all_results
