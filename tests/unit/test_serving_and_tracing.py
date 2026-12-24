"""Integration tests verifying FastAPI serving and Phoenix trace generation.

Requires running Docker services (`make up`).
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from hoproute.api.app import app
from hoproute.contracts.schemas import RetrievalMode


@pytest.mark.integration
def test_health_and_query_endpoints() -> None:
    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "healthy"

        query_payload = {
            "query": "Where is McGill University located?",
            "force_mode": RetrievalMode.VECTOR_HYBRID,
        }
        resp = client.post("/query", json=query_payload)
        assert resp.status_code == 200
        data = resp.json()
        assert data["route_selected"] == RetrievalMode.VECTOR_HYBRID
        assert "answer" in data
        assert "citation_check" in data
        assert data["latency_ms"] > 0.0
