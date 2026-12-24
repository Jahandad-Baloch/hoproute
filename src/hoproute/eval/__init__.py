"""Public evaluation re-exports for IR metrics, bootstrap comparisons, and MLflow ablations.

Key entry points: `evaluate_retrieval_batch`, `paired_bootstrap_ci`,
`run_vector_ablation`, `AblationConfig`.
"""

from hoproute.eval.ablation import AblationConfig, run_vector_ablation
from hoproute.eval.metrics import (
    BootstrapComparison,
    QueryEvalRecord,
    evaluate_retrieval_batch,
    full_support_recall_at_k,
    mrr_at_k,
    ndcg_at_k,
    paired_bootstrap_ci,
    recall_at_k,
)

__all__ = [
    "AblationConfig",
    "BootstrapComparison",
    "QueryEvalRecord",
    "evaluate_retrieval_batch",
    "full_support_recall_at_k",
    "mrr_at_k",
    "ndcg_at_k",
    "paired_bootstrap_ci",
    "recall_at_k",
    "run_vector_ablation",
]
