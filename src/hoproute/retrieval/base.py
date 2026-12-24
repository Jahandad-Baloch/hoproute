# src/hoproute/retrieval/base.py
"""Shared `BaseRetriever` protocol across Vector, Graph, and Hybrid retrieval pipelines.

Key entry points: `BaseRetriever`.
"""

from __future__ import annotations

from typing import Protocol

from hoproute.contracts.schemas import RetrievedChunk


class BaseRetriever(Protocol):
    @property
    def name(self) -> str: ...

    def retrieve(self, query: str, top_k: int = 10) -> list[RetrievedChunk]: ...
