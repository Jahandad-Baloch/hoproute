"""Resumable LLM knowledge triple extraction with 5-chunk packing and circuit breaker.

Normalizes ambiguous Unicode/wiki quotes before prompting, disables thinking overhead,
packs up to N chunks per OpenRouter request (indexed 1..N to avoid hex-ID typos),
salvages valid triples from minor JSON syntax glitches, and aborts fast on outages.

Key entry points:
`extract_triples_for_chunk()`, `extract_triples_batch()`, `load_raw_triples_jsonl()`.
"""

from __future__ import annotations

import json
import re
import threading
import unicodedata
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

from hoproute.contracts.schemas import CorpusChunk, ExtractedTriple
from hoproute.generation.llm_client import LLMClient, strip_json_fences

EXTRACTION_SYSTEM_PROMPT = (
    "You extract factual knowledge-graph triples from encyclopedic paragraphs. "
    "Rules:\n"
    "1. Use EXACT entity surface names as they appear in the title or text.\n"
    "2. Resolve pronouns (he, she, it, the film) to the named entity from the paragraph.\n"
    "3. Keep subject and object concise noun phrases (1-5 words, no full sentences).\n"
    "4. Use concise UPPER_SNAKE_CASE relation labels (e.g., FOUNDED_IN, DIRECTED_BY, LOCATED_IN).\n"
    "5. Return at most 8 high-signal triples per paragraph as valid JSON."
)

_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200e\u200f\u202a-\u202e\ufeff\u00ad]")
_TRIPLE_OBJ_RE = re.compile(r"\{[^{}]*\"subject\"[^{}]*\"object\"[^{}]*\}", re.DOTALL)


def normalize_prompt_text(text: str) -> str:
    """Clean ambiguous Unicode, zero-width chars, and wiki quotes without altering chunk_ids."""
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = _ZERO_WIDTH_RE.sub("", cleaned)
    cleaned = cleaned.replace("``", '"').replace("''", '"')
    return re.sub(r"\s+", " ", cleaned).strip()


def salvage_triples(raw_text: str, max_triples: int = 8) -> list[ExtractedTriple]:
    """Parse JSON normally, falling back to object-by-object salvage on minor quote errors."""
    cleaned = strip_json_fences(raw_text)
    try:
        parsed = ExtractionResponse.model_validate_json(cleaned)
        return parsed.triples[:max_triples]
    except (ValidationError, ValueError):
        pass

    salvaged: list[ExtractedTriple] = []
    for match in _TRIPLE_OBJ_RE.findall(raw_text):
        try:
            salvaged.append(ExtractedTriple.model_validate_json(match))
        except (ValidationError, ValueError):
            continue
        if len(salvaged) >= max_triples:
            break
    return salvaged


class ExtractionResponse(BaseModel):
    triples: list[ExtractedTriple] = Field(default_factory=list)


class PackedChunkItem(BaseModel):
    chunk_index: int = Field(ge=1)
    triples: list[ExtractedTriple] = Field(default_factory=list)


class PackedExtractionResponse(BaseModel):
    items: list[PackedChunkItem] = Field(default_factory=list)


class RawChunkExtraction(BaseModel):
    chunk_id: str
    title: str
    triples: list[ExtractedTriple] = Field(default_factory=list)
    model: str = "unknown"
    cost_usd: float = 0.0
    error: str | None = None


def extract_triples_for_chunk(
    chunk: CorpusChunk,
    llm: LLMClient,
    max_triples: int = 8,
    max_tokens: int = 900,
) -> RawChunkExtraction:
    title = normalize_prompt_text(chunk.title)
    text = normalize_prompt_text(chunk.text)
    user_prompt = (
        f"Title: {title}\nText: {text}\n\n"
        'Return JSON: {"triples": [{"subject": "...", "subject_type": "...", '
        '"relation": "...", "object": "...", "object_type": "...", "confidence": 0.9}]}'
    )
    messages = [
        {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    try:
        res = llm.complete(
            messages=messages,
            temperature=0.0,
            max_tokens=max_tokens,
            json_mode=True,
            strict_json=False,
        )
        triples = salvage_triples(res.text, max_triples=max_triples)
        if not triples and '"triples"' not in res.text:
            raise ValueError(f"Unparseable response: {res.text[:160]}")
        return RawChunkExtraction(
            chunk_id=chunk.chunk_id,
            title=chunk.title,
            triples=triples,
            model=res.model,
            cost_usd=0.0 if res.cached else res.cost_usd,
        )
    except (ValidationError, RuntimeError, ValueError) as exc:
        return RawChunkExtraction(
            chunk_id=chunk.chunk_id,
            title=chunk.title,
            triples=[],
            model=llm.models[0],
            error=str(exc)[:300],
        )


def extract_triples_packed(
    batch: list[CorpusChunk],
    llm: LLMClient,
    max_triples: int = 8,
    max_tokens: int = 2400,
) -> list[RawChunkExtraction]:
    """Extract triples for 2-5 chunks in a single API call using 1..N integer indices."""
    if len(batch) <= 1:
        return [
            extract_triples_for_chunk(c, llm, max_triples=max_triples, max_tokens=max_tokens)
            for c in batch
        ]

    blocks = [
        f"[{idx}] Title: {normalize_prompt_text(c.title)}\nText: {normalize_prompt_text(c.text)}"
        for idx, c in enumerate(batch, start=1)
    ]
    user_prompt = (
        "Extract triples for each numbered paragraph below. "
        'Return strict JSON: {"items": [{"chunk_index": 1, "triples": [{"subject": "...", '
        '"subject_type": "...", "relation": "...", "object": "...", "object_type": "...", '
        '"confidence": 0.9}]}, ...]}.\n\n' + "\n\n".join(blocks)
    )
    messages = [
        {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    try:
        res = llm.complete(
            messages=messages,
            temperature=0.0,
            max_tokens=max_tokens,
            json_mode=True,
            strict_json=False,
        )
        cleaned = strip_json_fences(res.text)
        parsed = PackedExtractionResponse.model_validate_json(cleaned)
        by_idx = {item.chunk_index: item.triples[:max_triples] for item in parsed.items}
        per_chunk_cost = (0.0 if res.cached else res.cost_usd) / max(1, len(batch))

        out: list[RawChunkExtraction] = []
        for idx, chunk in enumerate(batch, start=1):
            if idx in by_idx:
                out.append(
                    RawChunkExtraction(
                        chunk_id=chunk.chunk_id,
                        title=chunk.title,
                        triples=by_idx[idx],
                        model=res.model,
                        cost_usd=per_chunk_cost,
                    )
                )
            else:
                out.append(
                    extract_triples_for_chunk(chunk, llm, max_triples=max_triples, max_tokens=900)
                )
        return out
    except (ValidationError, RuntimeError, ValueError, json.JSONDecodeError):
        # Fallback to individual extraction only for this small batch
        return [
            extract_triples_for_chunk(c, llm, max_triples=max_triples, max_tokens=900)
            for c in batch
        ]


def load_raw_triples_jsonl(path: Path) -> list[RawChunkExtraction]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [RawChunkExtraction.model_validate_json(line) for line in f if line.strip()]


def extract_triples_batch(
    chunks: list[CorpusChunk],
    llm: LLMClient,
    output_path: Path,
    max_triples: int = 8,
    max_tokens: int = 2400,
    max_workers: int = 1,
    pack_size: int = 1,
    max_consecutive_errors: int = 20,
    on_progress: Callable[[int, int, float], None] | None = None,
) -> list[RawChunkExtraction]:
    """Resumably extract triples with optional chunk packing and
    consecutive-error circuit breaker."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    existing_ok = {
        rec.chunk_id: rec for rec in load_raw_triples_jsonl(output_path) if rec.error is None
    }

    with output_path.open("w", encoding="utf-8") as f:
        for rec in existing_ok.values():
            f.write(rec.model_dump_json() + "\n")

    results: list[RawChunkExtraction] = list(existing_ok.values())
    pending = [c for c in chunks if c.chunk_id not in existing_ok]
    if not pending:
        return results

    groups = [pending[i : i + max(1, pack_size)] for i in range(0, len(pending), max(1, pack_size))]
    total_cost = sum(r.cost_usd for r in existing_ok.values())
    done_count = 0
    consecutive_errors = 0
    write_lock = threading.Lock()

    def _run_group(group: list[CorpusChunk]) -> list[RawChunkExtraction]:
        if len(group) == 1:
            return [
                extract_triples_for_chunk(
                    group[0], llm, max_triples=max_triples, max_tokens=min(max_tokens, 1000)
                )
            ]
        return extract_triples_packed(group, llm, max_triples=max_triples, max_tokens=max_tokens)

    with output_path.open("a", encoding="utf-8") as f:
        if max_workers <= 1:
            for group in groups:
                recs = _run_group(group)
                for rec in recs:
                    done_count += 1
                    total_cost += rec.cost_usd
                    f.write(rec.model_dump_json() + "\n")
                    results.append(rec)
                    consecutive_errors = 0 if rec.error is None else consecutive_errors + 1
                f.flush()
                if on_progress is not None:
                    on_progress(done_count, len(pending), total_cost)
                if consecutive_errors >= max_consecutive_errors:
                    raise RuntimeError(
                        f"Circuit breaker tripped after {consecutive_errors} consecutive errors. "
                        f"Last error: {recs[-1].error}"
                    )
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = [pool.submit(_run_group, g) for g in groups]
                for fut in as_completed(futures):
                    recs = fut.result()
                    with write_lock:
                        for rec in recs:
                            done_count += 1
                            total_cost += rec.cost_usd
                            f.write(rec.model_dump_json() + "\n")
                            results.append(rec)
                            consecutive_errors = 0 if rec.error is None else consecutive_errors + 1
                        f.flush()
                        if on_progress is not None:
                            on_progress(done_count, len(pending), total_cost)
                        if consecutive_errors >= max_consecutive_errors:
                            for pending_fut in futures:
                                pending_fut.cancel()
                            raise RuntimeError(
                                f"Circuit breaker tripped after "
                                f"{consecutive_errors} consecutive errors. "
                                f"Last error: {recs[-1].error}"
                            )

    return results
