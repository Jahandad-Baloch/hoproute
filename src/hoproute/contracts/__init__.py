"""Public contract re-exports for HopRoute settings and domain schemas.

Key entry points: `HopRouteSettings`, `get_settings`, `CorpusChunk`, `NormalizedQuestion`,
`RetrievedChunk`, `VerifiedTriple`, `QueryResponse`.
"""

from hoproute.contracts.config import HopRouteSettings, get_settings
from hoproute.contracts.schemas import (
    CitationCheckResult,
    CorpusChunk,
    ExtractedTriple,
    NormalizedQuestion,
    QueryResponse,
    RetrievalMode,
    RetrievedChunk,
    VerifiedTriple,
)

__all__ = [
    "CitationCheckResult",
    "CorpusChunk",
    "ExtractedTriple",
    "HopRouteSettings",
    "NormalizedQuestion",
    "QueryResponse",
    "RetrievalMode",
    "RetrievedChunk",
    "VerifiedTriple",
    "get_settings",
]
