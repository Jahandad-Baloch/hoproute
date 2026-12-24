# src/hoproute/retrieval/__init__.py
"""Unified retrieval protocols and vector/graph/hybrid retriever implementations.

Key entry points: `BaseRetriever`, `VectorRetriever`, `GraphRetriever`, `HybridRetriever`.
"""

from hoproute.retrieval.base import BaseRetriever
from hoproute.retrieval.graph import GraphRetriever
from hoproute.retrieval.hybrid import HybridRetriever, fuse_rrf
from hoproute.retrieval.vector import VectorRetriever

__all__ = [
    "BaseRetriever",
    "GraphRetriever",
    "HybridRetriever",
    "VectorRetriever",
    "fuse_rrf",
]
