"""Learned Query Router predicting optimal retrieval paths with MLflow Model Registry tracking.

Key entry points: `LearnedRouter`, `extract_query_features`, `train_and_register_router`.
"""

from hoproute.router.classifier import (
    LearnedRouter,
    RouterEvaluationResult,
    rule_based_router,
    train_and_register_router,
)
from hoproute.router.features import FEATURE_NAMES, extract_query_features

__all__ = [
    "FEATURE_NAMES",
    "LearnedRouter",
    "RouterEvaluationResult",
    "extract_query_features",
    "rule_based_router",
    "train_and_register_router",
]
