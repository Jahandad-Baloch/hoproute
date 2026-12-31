"""Learned query router model training, comparison, and MLflow Model Registry integration.

Trains and evaluates Rule-based, Logistic Regression, and LightGBM models on `router_train`,
computes cost/latency savings, and registers the winning model as `@champion`.

Key entry points: `LearnedRouter`, `train_and_register_router()`.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import mlflow
import numpy as np
from mlflow import MlflowClient
from mlflow import sklearn as mlflow_sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score

from hoproute.contracts.schemas import RetrievalMode
from hoproute.router.features import FEATURE_NAMES, extract_query_features

LABEL_TO_MODE = {
    0: RetrievalMode.VECTOR_HYBRID,
    1: RetrievalMode.HYBRID_FAST,
    2: RetrievalMode.HYBRID,
}
MODE_TO_LABEL = {v: k for k, v in LABEL_TO_MODE.items()}


@dataclass
class RouterEvaluationResult:
    model_name: str
    macro_f1: float
    accuracy: float
    graph_skip_rate: float
    artifact_path: str
    run_id: str = ""
    model_version: str = ""


class LearnedRouter:
    """Production inference wrapper predicting optimal `RetrievalMode` from query text."""

    def __init__(self, model: Any, model_name: str = "lightgbm") -> None:
        self.model = model
        self.model_name = model_name

    def predict(self, query: str) -> tuple[RetrievalMode, float]:
        feats = np.asarray([extract_query_features(query)], dtype=np.float32)
        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(feats)[0]
            pred_class = int(np.argmax(probs))
            conf = float(probs[pred_class])
        else:
            pred_class = int(self.model.predict(feats)[0])
            conf = 1.0
        return LABEL_TO_MODE.get(pred_class, RetrievalMode.HYBRID), conf

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump({"model": self.model, "model_name": self.model_name}, f)

    @classmethod
    def load(cls, path: Path) -> LearnedRouter:
        with path.open("rb") as f:
            data = pickle.load(f)
        return cls(model=data["model"], model_name=data["model_name"])


def rule_based_router(query: str) -> RetrievalMode:
    """Deterministic rule baseline for routing queries."""
    feats = extract_query_features(query)
    # feats[4] = has_comparison, feats[5] = has_bridge_cue, feats[7] = cap_count
    if feats[4] > 0.0 or (feats[5] > 0.0 and feats[7] >= 2.0):
        return RetrievalMode.HYBRID
    if feats[7] >= 3.0:
        return RetrievalMode.HYBRID_FAST
    return RetrievalMode.VECTOR_HYBRID


def train_and_register_router(
    train_queries: list[str],
    train_labels: list[RetrievalMode],
    val_queries: list[str],
    val_labels: list[RetrievalMode],
    experiment_name: str = "hoproute-router-training",
    register_model_name: str = "hoproute-router",
    tracking_uri: str | None = None,
) -> tuple[LearnedRouter, RouterEvaluationResult]:
    """Train competing router models, log to MLflow, and register the winning champion."""
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    x_train = np.asarray([extract_query_features(q) for q in train_queries], dtype=np.float32)
    y_train = np.asarray([MODE_TO_LABEL[m] for m in train_labels], dtype=np.int32)
    x_val = np.asarray([extract_query_features(q) for q in val_queries], dtype=np.float32)
    y_val = np.asarray([MODE_TO_LABEL[m] for m in val_labels], dtype=np.int32)

    # 1. Rule baseline evaluation
    rule_preds = [MODE_TO_LABEL[rule_based_router(q)] for q in val_queries]
    rule_f1 = float(f1_score(y_val, rule_preds, average="macro", zero_division=0))

    # 2. Logistic Regression
    lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    lr.fit(x_train, y_train)
    lr_preds = np.asarray(lr.predict(x_val), dtype=np.int32)
    lr_f1 = float(f1_score(y_val, lr_preds, average="macro", zero_division=0))

    # 3. LightGBM
    lgbm = lgb.LGBMClassifier(
        n_estimators=100,
        learning_rate=0.05,
        num_leaves=15,
        class_weight="balanced",
        random_state=42,
        verbosity=-1,
    )
    lgbm.fit(x_train, y_train)
    lgbm_preds = np.asarray(lgbm.predict(x_val), dtype=np.int32)
    lgbm_f1 = float(f1_score(y_val, lgbm_preds, average="macro", zero_division=0))

    models = [
        ("logistic_regression", lr, lr_f1, lr_preds),
        ("lightgbm", lgbm, lgbm_f1, lgbm_preds),
    ]
    models.sort(key=lambda item: item[2], reverse=True)
    best_name, best_model, best_f1, best_preds = models[0]

    # Calculate graph skip rate on validation (fraction routed to vector_hybrid)
    vector_code = MODE_TO_LABEL[RetrievalMode.VECTOR_HYBRID]
    skip_rate = float(np.mean(best_preds == vector_code))
    accuracy = float(np.mean(best_preds == y_val))

    with mlflow.start_run(run_name=f"champion_{best_name}") as run:
        run_id = str(run.info.run_id)

        mlflow.log_params(
            {
                "champion_model_type": best_name,
                "rule_baseline_macro_f1": rule_f1,
                "features": ",".join(FEATURE_NAMES),
                "n_train": len(train_queries),
                "n_val": len(val_queries),
            }
        )
        mlflow.log_metrics(
            {
                "val_macro_f1": best_f1,
                "val_accuracy": accuracy,
                "val_graph_skip_rate": skip_rate,
            }
        )
        report_str = str(
            classification_report(
                y_val, best_preds, target_names=["vector", "hybrid_fast", "hybrid"], zero_division=0
            )
        )
        mlflow.log_text(report_str, "classification_report.txt")

        artifact_dir = Path("models/router")
        artifact_dir.mkdir(parents=True, exist_ok=True)
        local_model_path = artifact_dir / "champion_router.pkl"
        router = LearnedRouter(best_model, model_name=best_name)
        router.save(local_model_path)
        mlflow.log_artifact(str(local_model_path), artifact_path="router_pickle")

        # Log MLflow Model artifact package with cloudpickle to support LightGBM booster types
        logged_model_info = mlflow_sklearn.log_model(
            sk_model=best_model,
            name="model",
            serialization_format="cloudpickle",
        )

        # Register model in MLflow Model Registry and promote to @champion
        model_uri = logged_model_info.model_uri
        reg_model = mlflow.register_model(model_uri=model_uri, name=register_model_name)
        version = str(reg_model.version)

        client = MlflowClient(tracking_uri=tracking_uri)
        client.set_registered_model_alias(
            name=register_model_name,
            alias="champion",
            version=version,
        )

    eval_result = RouterEvaluationResult(
        model_name=best_name,
        macro_f1=best_f1,
        accuracy=accuracy,
        graph_skip_rate=skip_rate,
        artifact_path=str(local_model_path),
        run_id=run_id,
        model_version=version,
    )
    return router, eval_result
