"""Deterministic chunk-grounding gate ('LLMs extract, code verifies') for KG triples.

Verifies that both subject and object of every candidate triple appear in the source
chunk via normalized substring or content-token overlap, rejecting ungrounded edges.

Key entry points: `verify_triple_grounding()`, `verify_extractions()`.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from hoproute.contracts.schemas import CorpusChunk, ExtractedTriple, VerifiedTriple
from hoproute.ingestion.extractor import RawChunkExtraction

_STOPWORDS = frozenset(
    {"a", "an", "the", "of", "in", "on", "at", "for", "to", "and", "or", "by", "with"}
)
_NON_ALNUM_RE = re.compile(r"[^\w\s]|_")
_REL_CLEAN_RE = re.compile(r"[^A-Z0-9]+")


def normalize_surface(text: str) -> str:
    """Normalize Unicode, fold combining accents, and strip punctuation/underscores."""
    nfkc = unicodedata.normalize("NFKC", text)
    nfkd = unicodedata.normalize("NFKD", nfkc)
    stripped_accents = "".join(ch for ch in nfkd if unicodedata.category(ch) != "Mn")
    lowered = _NON_ALNUM_RE.sub(" ", stripped_accents.lower())
    return re.sub(r"\s+", " ", lowered).strip()


def normalize_relation(relation: str) -> str:
    cleaned = _REL_CLEAN_RE.sub("_", relation.strip().upper()).strip("_")
    return cleaned or "RELATED_TO"


def is_entity_grounded(
    entity: str,
    normalized_context: str,
    context_tokens: set[str],
    min_token_overlap: float = 0.65,
) -> bool:
    norm_ent = normalize_surface(entity)
    if not norm_ent:
        return False
    if norm_ent in normalized_context:
        return True

    ent_tokens = [t for t in norm_ent.split() if t not in _STOPWORDS]
    if not ent_tokens:
        ent_tokens = norm_ent.split()
    if not ent_tokens:
        return False

    matched = sum(1 for tok in ent_tokens if tok in context_tokens)
    return (matched / len(ent_tokens)) >= min_token_overlap


def verify_triple_grounding(
    triple: ExtractedTriple,
    chunk: CorpusChunk,
    min_token_overlap: float = 0.65,
) -> tuple[bool, VerifiedTriple | None, str | None]:
    """Validate that a candidate triple is non-trivial and grounded in `chunk`."""
    subj_norm = normalize_surface(triple.subject)
    obj_norm = normalize_surface(triple.object)
    if not subj_norm or not obj_norm:
        return False, None, "empty_entity"
    if subj_norm == obj_norm:
        return False, None, "self_loop"

    context_norm = normalize_surface(f"{chunk.title} {chunk.text}")
    context_tokens = set(context_norm.split())

    subj_ok = is_entity_grounded(
        triple.subject, context_norm, context_tokens, min_token_overlap=min_token_overlap
    )
    obj_ok = is_entity_grounded(
        triple.object, context_norm, context_tokens, min_token_overlap=min_token_overlap
    )

    if not (subj_ok and obj_ok):
        reason = (
            "both_ungrounded"
            if not (subj_ok or obj_ok)
            else ("subject_ungrounded" if not subj_ok else "object_ungrounded")
        )
        return False, None, reason

    verified = VerifiedTriple(
        subject=triple.subject.strip(),
        subject_type=triple.subject_type.strip() or "Entity",
        relation=normalize_relation(triple.relation),
        object=triple.object.strip(),
        object_type=triple.object_type.strip() or "Entity",
        confidence=triple.confidence,
        source_chunk_id=chunk.chunk_id,
        subject_grounded=True,
        object_grounded=True,
    )
    return True, verified, None


def verify_extractions(
    extractions: list[RawChunkExtraction],
    chunks_by_id: dict[str, CorpusChunk],
    min_token_overlap: float = 0.65,
) -> tuple[list[VerifiedTriple], list[dict[str, Any]]]:
    """Filter raw extractions into grounded `VerifiedTriple`s + audit reject log."""
    verified: list[VerifiedTriple] = []
    rejected: list[dict[str, Any]] = []

    for rec in extractions:
        chunk = chunks_by_id.get(rec.chunk_id)
        if chunk is None:
            continue
        for triple in rec.triples:
            ok, v_triple, reason = verify_triple_grounding(
                triple, chunk, min_token_overlap=min_token_overlap
            )
            if ok and v_triple is not None:
                verified.append(v_triple)
            else:
                rejected.append(
                    {
                        "chunk_id": rec.chunk_id,
                        "reason": reason,
                        "triple": triple.model_dump(),
                    }
                )

    return verified, rejected
