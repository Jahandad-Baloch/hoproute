"""Knowledge graph extraction, deterministic grounding gate, and two-stage entity resolution.

Key entry points: `extract_triples_for_chunk()`, `verify_extractions()`,
`TwoStageEntityResolver`, `RawChunkExtraction`.
"""

from hoproute.ingestion.extractor import (
    ExtractionResponse,
    RawChunkExtraction,
    extract_triples_batch,
    extract_triples_for_chunk,
    load_raw_triples_jsonl,
)
from hoproute.ingestion.grounding import verify_extractions, verify_triple_grounding
from hoproute.ingestion.resolver import (
    ResolvedEdge,
    ResolvedEntity,
    TwoStageEntityResolver,
)

__all__ = [
    "ExtractionResponse",
    "RawChunkExtraction",
    "ResolvedEdge",
    "ResolvedEntity",
    "TwoStageEntityResolver",
    "extract_triples_batch",
    "extract_triples_for_chunk",
    "load_raw_triples_jsonl",
    "verify_extractions",
    "verify_triple_grounding",
]
