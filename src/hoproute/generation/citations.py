"""Deterministic post-generation citation extractor and verifier.

Checks that every inline `[chunk_id]` cited in a generated answer exists in the
retrieved context pool and computes exact `citation_precision`.

Key entry points: `verify_citations()`, `extract_cited_chunk_ids()`, `strip_citations()`.
"""

from __future__ import annotations

import re

from hoproute.contracts.schemas import CitationCheckResult, RetrievedChunk

_BRACKET_RE = re.compile(r"\[([^\[\]]+)\]")
_ABSTAIN_PREFIX = "ABSTAIN:"

_PROSE_ABSTAIN_MARKERS = (
    "insufficient evidence",
    "does not contain enough evidence",
    "do not contain enough evidence",
    "does not provide enough information",
    "no information provided in the context",
    "not enough information in the provided context",
    "cannot be determined from the provided context",
)


def is_abstention(answer_text: str) -> bool:
    low = answer_text.strip().lower()
    if low.startswith(_ABSTAIN_PREFIX.lower()):
        return True
    if any(marker in low for marker in _PROSE_ABSTAIN_MARKERS):
        return True
    return low.startswith("no ") and "provided in the context" in low


def extract_cited_chunk_ids(
    answer_text: str,
    allowed_ids: set[str] | None = None,
) -> list[str]:
    """Extract candidate chunk IDs from inline `[id]` or `[id1, id2]` citations."""
    seen: set[str] = set()
    ordered: list[str] = []
    for raw_group in _BRACKET_RE.findall(answer_text):
        for part in raw_group.split(","):
            token = part.strip().strip("`\"'")
            if not token or " " in token:
                continue
            if len(token) < 4 and (allowed_ids is None or token not in allowed_ids):
                continue
            if token not in seen:
                seen.add(token)
                ordered.append(token)
    return ordered


def strip_citations(answer_text: str) -> str:
    """Remove `[chunk_id]` brackets prior to EM/F1 answer scoring."""
    cleaned = _BRACKET_RE.sub("", answer_text)
    return re.sub(r"\s+", " ", cleaned).strip()


def verify_citations(
    answer_text: str,
    retrieved_chunks: list[RetrievedChunk],
    require_citation_when_answered: bool = True,
) -> CitationCheckResult:
    """Deterministically verify all cited IDs belong to `retrieved_chunks`."""
    if is_abstention(answer_text):
        return CitationCheckResult(
            cited_chunk_ids=[],
            valid_chunk_ids=[],
            invalid_chunk_ids=[],
            citation_precision=1.0,
            passed=True,
        )

    allowed = {c.chunk_id for c in retrieved_chunks}
    cited = extract_cited_chunk_ids(answer_text, allowed_ids=allowed)
    valid = [cid for cid in cited if cid in allowed]
    invalid = [cid for cid in cited if cid not in allowed]

    if not cited:
        precision = 0.0 if require_citation_when_answered else 1.0
        passed = not require_citation_when_answered
    else:
        precision = len(valid) / len(cited)
        passed = len(invalid) == 0

    return CitationCheckResult(
        cited_chunk_ids=cited,
        valid_chunk_ids=valid,
        invalid_chunk_ids=invalid,
        citation_precision=precision,
        passed=passed,
    )
