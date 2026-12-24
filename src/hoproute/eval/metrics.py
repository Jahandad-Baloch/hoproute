"""Deterministic IR metrics, cohort aggregation, and paired bootstrap significance testing.

Scores retrieved chunk rankings against gold supporting paragraphs overall and broken
down by dataset and hop count (`1_hop`, `2_hop`, `3plus_hop`).

Key entry points: `recall_at_k()`, `full_support_recall_at_k()`, `mrr_at_k()`, `ndcg_at_k()`,
`evaluate_retrieval_batch()`, `paired_bootstrap_ci()`.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from hoproute.contracts.schemas import NormalizedQuestion, RetrievedChunk


def _dedupe_preserve_order(ids: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for cid in ids:
        if cid not in seen:
            seen.add(cid)
            out.append(cid)
    return out


def recall_at_k(retrieved_ids: list[str], gold_ids: list[str], k: int) -> float:
    """Fraction of unique gold supporting chunks present in the top-k results."""
    if not gold_ids or k <= 0:
        return 0.0
    gold_set = set(gold_ids)
    top_k = set(_dedupe_preserve_order(retrieved_ids)[:k])
    return len(gold_set & top_k) / len(gold_set)


def full_support_recall_at_k(retrieved_ids: list[str], gold_ids: list[str], k: int) -> float:
    """1.0 iff ALL gold supporting chunks appear in top-k (critical for multi-hop)."""
    if not gold_ids or k <= 0:
        return 0.0
    gold_set = set(gold_ids)
    top_k = set(_dedupe_preserve_order(retrieved_ids)[:k])
    return 1.0 if gold_set.issubset(top_k) else 0.0


def mrr_at_k(retrieved_ids: list[str], gold_ids: list[str], k: int) -> float:
    """Mean Reciprocal Rank of the first gold chunk within top-k."""
    if not gold_ids or k <= 0:
        return 0.0
    gold_set = set(gold_ids)
    for rank, cid in enumerate(_dedupe_preserve_order(retrieved_ids)[:k], start=1):
        if cid in gold_set:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_ids: list[str], gold_ids: list[str], k: int) -> float:
    """Binary-relevance Normalized Discounted Cumulative Gain at k."""
    if not gold_ids or k <= 0:
        return 0.0
    gold_set = set(gold_ids)
    ranked = _dedupe_preserve_order(retrieved_ids)[:k]

    dcg = 0.0
    for rank, cid in enumerate(ranked, start=1):
        if cid in gold_set:
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(len(gold_set), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0.0 else 0.0


class QueryEvalRecord(BaseModel):
    question_id: str
    dataset: str
    hop_count: int
    latency_ms: float
    metrics: dict[str, float] = Field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class BootstrapComparison:
    metric: str
    baseline_mean: float
    challenger_mean: float
    mean_diff: float
    ci_low: float
    ci_high: float
    p_value: float
    n_queries: int

    def as_dict(self) -> dict[str, float | int | str]:
        return {
            "metric": self.metric,
            "baseline_mean": round(self.baseline_mean, 4),
            "challenger_mean": round(self.challenger_mean, 4),
            "mean_diff": round(self.mean_diff, 4),
            "ci_low": round(self.ci_low, 4),
            "ci_high": round(self.ci_high, 4),
            "p_value": round(self.p_value, 4),
            "n_queries": self.n_queries,
        }


def paired_bootstrap_ci(
    baseline_scores: list[float],
    challenger_scores: list[float],
    metric_name: str = "metric",
    n_resamples: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> BootstrapComparison:
    """Compute paired bootstrap confidence interval for (challenger - baseline)."""
    if len(baseline_scores) != len(challenger_scores):
        raise ValueError("Paired scores must have identical length.")
    n = len(baseline_scores)
    if n == 0:
        raise ValueError("Cannot run bootstrap on empty score lists.")

    base_arr = np.asarray(baseline_scores, dtype=np.float64)
    chal_arr = np.asarray(challenger_scores, dtype=np.float64)
    diffs = chal_arr - base_arr
    observed_diff = float(diffs.mean())

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = diffs[idx].mean(axis=1)

    alpha = 1.0 - ci
    ci_low = float(np.quantile(boot_means, alpha / 2.0))
    ci_high = float(np.quantile(boot_means, 1.0 - alpha / 2.0))

    # Centered null distribution for two-sided paired bootstrap p-value
    centered = boot_means - observed_diff
    p_val = float(np.mean(np.abs(centered) >= abs(observed_diff)))

    return BootstrapComparison(
        metric=metric_name,
        baseline_mean=float(base_arr.mean()),
        challenger_mean=float(chal_arr.mean()),
        mean_diff=observed_diff,
        ci_low=ci_low,
        ci_high=ci_high,
        p_value=min(1.0, p_val),
        n_queries=n,
    )


def _summarize_records(records: list[QueryEvalRecord]) -> dict[str, float]:
    if not records:
        return {}
    metric_keys = list(records[0].metrics.keys())
    summary: dict[str, float] = {
        key: float(np.mean([r.metrics[key] for r in records])) for key in metric_keys
    }
    latencies = np.asarray([r.latency_ms for r in records], dtype=np.float64)
    summary["latency_p50_ms"] = float(np.percentile(latencies, 50))
    summary["latency_p95_ms"] = float(np.percentile(latencies, 95))
    summary["count"] = float(len(records))
    return summary


def evaluate_retrieval_batch(
    questions: list[NormalizedQuestion],
    retrieved_per_question: dict[str, list[RetrievedChunk]],
    latencies_ms: dict[str, float] | None = None,
    ks: tuple[int, ...] = (5, 10),
) -> tuple[list[QueryEvalRecord], dict[str, Any]]:
    """Score retrieved results and aggregate overall + by dataset + by hop_count."""
    records: list[QueryEvalRecord] = []
    by_dataset: dict[str, list[QueryEvalRecord]] = defaultdict(list)
    by_hop: dict[str, list[QueryEvalRecord]] = defaultdict(list)

    for q in questions:
        chunks = retrieved_per_question.get(q.id, [])
        cids = [c.chunk_id for c in chunks]
        q_metrics: dict[str, float] = {}
        for k in ks:
            q_metrics[f"recall@{k}"] = recall_at_k(cids, q.gold_chunk_ids, k)
            q_metrics[f"full_support_recall@{k}"] = full_support_recall_at_k(
                cids, q.gold_chunk_ids, k
            )
            q_metrics[f"mrr@{k}"] = mrr_at_k(cids, q.gold_chunk_ids, k)
            q_metrics[f"ndcg@{k}"] = ndcg_at_k(cids, q.gold_chunk_ids, k)

        rec = QueryEvalRecord(
            question_id=q.id,
            dataset=q.dataset,
            hop_count=q.hop_count,
            latency_ms=(latencies_ms or {}).get(q.id, 0.0),
            metrics=q_metrics,
        )
        records.append(rec)
        by_dataset[q.dataset].append(rec)
        hop_bucket = "3plus_hop" if q.hop_count >= 3 else f"{q.hop_count}_hop"
        by_hop[hop_bucket].append(rec)

    report = {
        "overall": _summarize_records(records),
        "by_dataset": {k: _summarize_records(v) for k, v in sorted(by_dataset.items())},
        "by_hop": {k: _summarize_records(v) for k, v in sorted(by_hop.items())},
    }
    return records, report
