"""Offline unit tests for HopRoute's query feature extractor, router models, and MLflow registry.

Mocks MLflow tracking/registry calls and runs inside `tmp_path` so local production
artifacts (`models/router/champion_router.pkl`) remain untouched.

Key entry points: `test_extract_query_features_and_rule_router()`,
`test_learned_router_predict_and_persistence()`, `test_train_and_register_router_mocked_mlflow()`.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hoproute.contracts.schemas import RetrievalMode
from hoproute.router import classifier as clf_mod
from hoproute.router.classifier import (
    LearnedRouter,
    rule_based_router,
    train_and_register_router,
)
from hoproute.router.features import FEATURE_NAMES, extract_query_features


def test_extract_query_features_and_rule_router() -> None:
    simple = "Tell me about Vortex Logistics."
    feats_simple = extract_query_features(simple)
    assert len(feats_simple) == len(FEATURE_NAMES)
    assert feats_simple[4] == 0.0  # no comparison cue
    assert feats_simple[5] == 0.0  # no bridge cue
    assert rule_based_router(simple) == RetrievalMode.VECTOR_HYBRID

    where_q = "Where is Vortex Logistics?"
    feats_where = extract_query_features(where_q)
    assert feats_where[8] == 2.0  # "where"
    assert rule_based_router(where_q) == RetrievalMode.HYBRID

    comp_bridge = (
        "Do both directors of The Family Honor 1917 and City Lights share the same nationality?"
    )
    feats_comp = extract_query_features(comp_bridge)
    assert feats_comp[4] == 1.0  # "both", "same", "share"
    assert feats_comp[7] >= 2.0  # capitalized spans
    assert feats_comp[9] >= 1.0  # "1917" numeric token
    assert rule_based_router(comp_bridge) == RetrievalMode.HYBRID

    multi_cap = "Compare Alice Smith, Bob Jones, and Charlie Brown in Delta Force?"
    # assert rule_based_router(multi_cap) == RetrievalMode.GRAPH
    assert rule_based_router(multi_cap) == RetrievalMode.HYBRID_FAST

    assert extract_query_features("When was it founded?")[8] == 3.0
    assert extract_query_features("Which film is the oldest?")[3] == 1.0
    assert extract_query_features("Explain quantum mechanics")[8] == 0.0


def test_learned_router_predict_and_persistence(tmp_path: Path) -> None:
    class _ProbModel:
        def predict_proba(self, x: np.ndarray) -> np.ndarray:
            return np.asarray([[0.1, 0.2, 0.7]], dtype=np.float32)

    class _NoProbModel:
        def predict(self, x: np.ndarray) -> np.ndarray:
            return np.asarray([1], dtype=np.int32)

    r_prob = LearnedRouter(_ProbModel(), model_name="prob_stub")
    mode, conf = r_prob.predict("Who founded Helios?")
    assert mode == RetrievalMode.HYBRID
    assert conf == pytest.approx(0.7)

    r_noprob = LearnedRouter(_NoProbModel(), model_name="noprob_stub")
    mode2, conf2 = r_noprob.predict("Who founded Helios?")
    assert mode2 == RetrievalMode.HYBRID_FAST
    assert conf2 == 1.0

    # Save and reload real picklable sklearn estimator
    from sklearn.linear_model import LogisticRegression

    lr = LogisticRegression().fit(np.zeros((3, len(FEATURE_NAMES))), [0, 1, 2])
    ckpt = tmp_path / "router.pkl"
    LearnedRouter(lr, model_name="logreg").save(ckpt)
    loaded = LearnedRouter.load(ckpt)
    pred_mode, pred_conf = loaded.predict("Where is McGill University?")
    assert isinstance(pred_mode, RetrievalMode)
    assert 0.0 <= pred_conf <= 1.0


def test_train_and_register_router_mocked_mlflow(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)

    train_qs = [
        "Where is Alpha located?",
        "What is Beta?",
        "Who founded Gamma in 2010?",
        "Do both Delta and Echo share the same director?",
        "Which film by Frank has the older actor?",
        "When did George die in the city where Henry was born?",
        "Where is India?",
        "Do both Jack and Kate live in the same city?",
        "Who directed Leo's earliest film?",
    ]
    train_labels = [
        RetrievalMode.VECTOR_HYBRID,
        RetrievalMode.VECTOR_HYBRID,
        RetrievalMode.HYBRID_FAST,
        RetrievalMode.HYBRID,
        RetrievalMode.HYBRID,
        RetrievalMode.HYBRID,
        RetrievalMode.VECTOR_HYBRID,
        RetrievalMode.HYBRID,
        RetrievalMode.HYBRID_FAST,
    ]
    val_qs = [
        "Where is Omega?",
        "Who founded Sigma?",
        "Do both Zeta and Theta share the same founder?",
    ]
    val_labels = [
        RetrievalMode.VECTOR_HYBRID,
        RetrievalMode.HYBRID_FAST,
        RetrievalMode.HYBRID,
    ]

    aliases_set: list[tuple[str, str, str]] = []

    class _FakeRun:
        def __init__(self, run_name: str) -> None:
            self.info = SimpleNamespace(run_id="run_router_001")

        def __enter__(self) -> _FakeRun:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    class _FakeClient:
        def __init__(self, tracking_uri: str | None = None) -> None:
            self.tracking_uri = tracking_uri

        def set_registered_model_alias(self, name: str, alias: str, version: str) -> None:
            aliases_set.append((name, alias, version))

    monkeypatch.setattr(clf_mod.mlflow, "set_tracking_uri", lambda uri: None)
    monkeypatch.setattr(clf_mod.mlflow, "set_experiment", lambda name: None)
    monkeypatch.setattr(clf_mod.mlflow, "start_run", lambda run_name: _FakeRun(run_name))
    monkeypatch.setattr(clf_mod.mlflow, "log_params", lambda p: None)
    monkeypatch.setattr(clf_mod.mlflow, "log_metrics", lambda m: None)
    monkeypatch.setattr(clf_mod.mlflow, "log_text", lambda txt, path: None)
    monkeypatch.setattr(clf_mod.mlflow, "log_artifact", lambda p, artifact_path: None)
    monkeypatch.setattr(
        clf_mod.mlflow_sklearn,
        "log_model",
        lambda sk_model, name, serialization_format: SimpleNamespace(
            model_uri="runs:/run_router_001/model"
        ),
    )
    monkeypatch.setattr(
        clf_mod.mlflow,
        "register_model",
        lambda model_uri, name: SimpleNamespace(version="1"),
    )
    monkeypatch.setattr(clf_mod, "MlflowClient", _FakeClient)

    router, res = train_and_register_router(
        train_queries=train_qs,
        train_labels=train_labels,
        val_queries=val_qs,
        val_labels=val_labels,
        tracking_uri="http://localhost:5000",
    )

    assert res.run_id == "run_router_001"
    assert res.model_version == "1"
    assert Path(res.artifact_path).exists()
    assert aliases_set == [("hoproute-router", "champion", "1")]
    pred_mode, _ = router.predict("Where is Ottawa?")
    assert isinstance(pred_mode, RetrievalMode)
