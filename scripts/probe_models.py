#!/usr/bin/env python3
"""Live OpenRouter model capability inspector and 5-sample diagnostic probe.

Queries `GET /api/v1/models` for exact `reasoning` parameters (`mandatory`,
`supported_efforts`, pricing), evaluates candidate models across 5 diverse chunks
from `corpus.jsonl` (single or reasoning-enabled), runs the Grounding Gate, and
archives complete request/reasoning/response payloads to `logs/model_probes/`.

Key entry points: `main()`.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from hoproute.contracts.config import get_settings
from hoproute.contracts.schemas import CorpusChunk
from hoproute.eval.ablation import load_chunks_jsonl
from hoproute.generation.llm_client import (
    LLMClient,
    LLMRequestConfig,
    fetch_openrouter_models,
)
from hoproute.ingestion.extractor import (
    EXTRACTION_SYSTEM_PROMPT,
    RawChunkExtraction,
    normalize_prompt_text,
    salvage_triples,
)
from hoproute.ingestion.grounding import verify_extractions

DEFAULT_PROBE_MODELS = [
    "nvidia/nemotron-3.5-lightning",
    "qwen/qwen4-35b-a3b",
    "google/gemma-4-26b-a4b-it",
    "inclusionai/ling-3.0-flash",
    "mistralai/mistral-nemo",
    "deepseek/deepseek-v4.1-flash-1214",
]


def select_diverse_chunks(chunks: list[CorpusChunk], count: int = 5) -> list[CorpusChunk]:
    """Pick diverse chunks spanning datasets, long paragraphs, and quote/Unicode edge cases."""
    by_ds: dict[str, list[CorpusChunk]] = {"musique": [], "2wiki": [], "hotpotqa": []}
    for c in chunks:
        for ds in c.source_datasets:
            if ds in by_ds:
                by_ds[ds].append(c)

    picked: list[CorpusChunk] = []
    seen_ids: set[str] = set()

    def _add(cand: CorpusChunk | None) -> None:
        if cand is not None and cand.chunk_id not in seen_ids:
            seen_ids.add(cand.chunk_id)
            picked.append(cand)

    # 1. Longest musique chunk (tests large-paragraph token budget + symbols)
    if by_ds["musique"]:
        _add(max(by_ds["musique"][:500], key=lambda c: len(c.text)))
    # 2. 2wiki chunk with quotes/non-ASCII (tests JSON escaping)
    quote_cands = [c for c in by_ds["2wiki"][:500] if '"' in c.text or "''" in c.text]
    _add(quote_cands[0] if quote_cands else (by_ds["2wiki"][0] if by_ds["2wiki"] else None))
    # 3. HotpotQA bridge chunk
    _add(by_ds["hotpotqa"][0] if by_ds["hotpotqa"] else None)
    # 4. Short/medium chunk
    short_cands = [c for c in chunks[:500] if 150 <= len(c.text) <= 350]
    _add(short_cands[0] if short_cands else None)
    # 5. Another dense multi-entity chunk
    for c in chunks:
        if len(picked) >= count:
            break
        _add(c)

    return picked[:count]


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect OpenRouter reasoning & probe 5 samples.")
    parser.add_argument(
        "--models",
        type=str,
        default=",".join(DEFAULT_PROBE_MODELS),
        help="Comma-separated OpenRouter model IDs to inspect and probe",
    )
    parser.add_argument(
        "--effort", type=str, default="none", help="Reasoning effort: none|minimal|low"
    )
    parser.add_argument("--samples", type=int, default=5, help="Number of diverse corpus chunks")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--inspect-only", action="store_true", help="Only query /api/v1/models")
    parser.add_argument("--corpus", type=Path, default=Path("data/processed/corpus.jsonl"))
    args = parser.parse_args()

    settings = get_settings()
    console = Console()
    models_to_test = [m.strip() for m in args.models.split(",") if m.strip()]

    # 1. Live capability & pricing discovery via GET /api/v1/models
    console.print("[bold]Querying OpenRouter GET /api/v1/models...[/bold]")
    catalog = fetch_openrouter_models(
        api_base=settings.openrouter_base_url,
        api_key=settings.openrouter_api_key or None,
    )

    cap_table = Table(title="Live OpenRouter Model Reasoning Capabilities & Pricing")
    for col in ("Model", "In $/M", "Out $/M", "Mandatory?", "Default On?", "Supported Efforts"):
        cap_table.add_column(col)

    for mid in models_to_test:
        meta = catalog.get(mid)
        if meta is None:
            cap_table.add_row(mid, "?", "?", "?", "?", "[red]NOT FOUND IN CATALOG[/red]")
            continue
        pricing = meta.get("pricing") or {}
        in_m = float(pricing.get("prompt") or 0.0) * 1_000_000
        out_m = float(pricing.get("completion") or 0.0) * 1_000_000
        r_meta = meta.get("reasoning")
        if not isinstance(r_meta, dict):
            cap_table.add_row(mid, f"${in_m:.3f}", f"${out_m:.3f}", "No (Non-reasoning)", "No", "—")
        else:
            efforts = ", ".join(r_meta.get("supported_efforts") or ["(gateway default)"])
            cap_table.add_row(
                mid,
                f"${in_m:.3f}",
                f"${out_m:.3f}",
                str(r_meta.get("mandatory", False)),
                str(r_meta.get("default_enabled", False)),
                efforts,
            )
    console.print(cap_table)

    if args.inspect_only:
        return 0

    chunks = load_chunks_jsonl(args.corpus)
    sample_chunks = select_diverse_chunks(chunks, count=args.samples)
    chunks_by_id = {c.chunk_id: c for c in sample_chunks}

    out_dir = Path("logs/model_probes")
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    out_file = out_dir / f"probe_{ts}_effort-{args.effort}.json"

    summary_table = Table(title=f"5-Sample Extraction Probe (requested effort={args.effort})")
    for col in (
        "Model",
        "OK/N",
        "Verified",
        "Rejected",
        "In Tok",
        "Vis Out",
        "Reason Tok",
        "Total Cost",
    ):
        summary_table.add_column(col, justify="right" if col != "Model" else "left")

    archive: dict[str, Any] = {
        "timestamp_utc": ts,
        "requested_effort": args.effort,
        "max_tokens": args.max_tokens,
        "sample_chunks": [c.model_dump() for c in sample_chunks],
        "models": {},
    }

    for mid in models_to_test:
        cfg = LLMRequestConfig(
            reasoning_effort=args.effort,
            reasoning_exclude=False,  # Keep reasoning_text visible for inspection
            provider_sort=settings.llm_provider_sort,
            require_parameters=True,
            openrouter_cache=False,  # Fresh uncached probe measurement
        )
        client = LLMClient(
            model=mid,
            api_key=settings.openrouter_api_key,
            api_base=settings.openrouter_base_url,
            cache_path=None,  # Do not read/pollute L1 cache during probe
            timeout_s=90.0,
            config=cfg,
        )

        raw_extractions: list[RawChunkExtraction] = []
        sample_logs: list[dict[str, Any]] = []
        tot_in = tot_vis = tot_reas = 0
        tot_cost = 0.0

        for chunk in sample_chunks:
            user_prompt = (
                f"Title: {normalize_prompt_text(chunk.title)}\n"
                f"Text: {normalize_prompt_text(chunk.text)}\n\n"
                'Return JSON: {"triples": [{"subject": "...", "subject_type": "...", '
                '"relation": "...", "object": "...", "object_type": "...", "confidence": 0.9}]}'
            )
            messages = [
                {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ]
            try:
                res = client.complete(
                    messages=messages,
                    temperature=0.0,
                    max_tokens=args.max_tokens,
                    json_mode=True,
                    strict_json=False,
                    use_cache=False,
                )
                triples = salvage_triples(res.text, max_triples=8)
                err = None if (triples or '"triples"' in res.text) else "unparseable_json"
                raw_extractions.append(
                    RawChunkExtraction(
                        chunk_id=chunk.chunk_id,
                        title=chunk.title,
                        triples=triples,
                        model=res.model,
                        cost_usd=res.cost_usd,
                        error=err,
                    )
                )
                tot_in += res.prompt_tokens
                tot_vis += res.visible_output_tokens
                tot_reas += res.reasoning_tokens
                tot_cost += res.cost_usd
                sample_logs.append(
                    {
                        "chunk_id": chunk.chunk_id,
                        "title": chunk.title,
                        "prompt_messages": messages,
                        "model_served": res.model,
                        "finish_reason": res.finish_reason,
                        "prompt_tokens": res.prompt_tokens,
                        "visible_output_tokens": res.visible_output_tokens,
                        "reasoning_tokens": res.reasoning_tokens,
                        "cost_usd": res.cost_usd,
                        "reasoning_text": res.reasoning_text,
                        "raw_content": res.text,
                        "parsed_triples": [t.model_dump() for t in triples],
                        "error": err,
                    }
                )
            except Exception as exc:
                raw_extractions.append(
                    RawChunkExtraction(chunk_id=chunk.chunk_id, title=chunk.title, error=str(exc))
                )
                sample_logs.append(
                    {
                        "chunk_id": chunk.chunk_id,
                        "title": chunk.title,
                        "prompt_messages": messages,
                        "error": str(exc),
                    }
                )

        verified, rejected = verify_extractions(raw_extractions, chunks_by_id)
        ok_n = sum(1 for r in raw_extractions if r.error is None)
        summary_table.add_row(
            mid,
            f"{ok_n}/{len(sample_chunks)}",
            str(len(verified)),
            str(len(rejected)),
            str(tot_in),
            str(tot_vis),
            str(tot_reas),
            f"${tot_cost:.5f}",
        )
        archive["models"][mid] = {
            "ok_count": ok_n,
            "verified_triples": len(verified),
            "rejected_triples": len(rejected),
            "rejected_details": rejected,
            "total_cost_usd": tot_cost,
            "samples": sample_logs,
        }

    out_file.write_text(json.dumps(archive, indent=2, ensure_ascii=False), encoding="utf-8")
    console.print(summary_table)
    console.print(f"[green]Full responses & reasoning traces archived to[/green]: {out_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
