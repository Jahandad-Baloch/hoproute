#!/usr/bin/env python3
"""Human calibration helper for `judge_calibration_100.jsonl`.

Hydrates cited and gold chunks from `corpus.jsonl` and `dev.jsonl`, exports a
human-readable Markdown review sheet (`--export-md`), or runs an interactive terminal
labeling session (`--interactive`) that computes Cohen's kappa (overall & non-abstain).

Key entry points: `main()`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt

from hoproute.eval.ablation import load_chunks_jsonl, load_questions_jsonl
from hoproute.eval.answer_metrics import cohens_kappa
from hoproute.generation.citations import extract_cited_chunk_ids, is_abstention


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _save_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def _hydrate_context(
    row: dict[str, Any],
    chunks_by_id: dict[str, str],
    gold_by_qid: dict[str, list[str]],
) -> list[str]:
    if isinstance(row.get("context_preview"), list) and row["context_preview"]:
        return [str(x) for x in row["context_preview"]]

    blocks: list[str] = []
    seen: set[str] = set()
    for cid in extract_cited_chunk_ids(str(row.get("answer", ""))):
        if cid in chunks_by_id and cid not in seen:
            seen.add(cid)
            blocks.append(f"[CITED {cid}] {chunks_by_id[cid]}")
    for cid in gold_by_qid.get(str(row.get("id", "")), []):
        if cid in chunks_by_id and cid not in seen:
            seen.add(cid)
            blocks.append(f"[GOLD {cid}] {chunks_by_id[cid]}")
    return blocks


def _print_kappa_report(rows: list[dict[str, Any]], console: Console) -> None:
    labeled = [r for r in rows if r.get("human_faithful") in (0, 1)]
    if not labeled:
        console.print("[yellow]No rows with human_faithful in (0, 1) yet.[/yellow]")
        return

    h_all = [int(r["human_faithful"]) for r in labeled]
    j_all = [int(r["judge_faithful"]) for r in labeled]
    agree_all = sum(1 for a, b in zip(h_all, j_all, strict=True) if a == b) / len(labeled)
    k_all = cohens_kappa(h_all, j_all)
    console.print(
        f"[bold]Overall (n={len(labeled)})[/bold]: agreement={agree_all:.1%}, kappa={k_all:.4f}"
    )

    non_abs = [r for r in labeled if not is_abstention(str(r.get("answer", "")))]
    if non_abs:
        h_na = [int(r["human_faithful"]) for r in non_abs]
        j_na = [int(r["judge_faithful"]) for r in non_abs]
        agree_na = sum(1 for a, b in zip(h_na, j_na, strict=True) if a == b) / len(non_abs)
        k_na = cohens_kappa(h_na, j_na)
        console.print(
            f"[bold]Non-abstaining only (n={len(non_abs)})[/bold]: "
            f"agreement={agree_na:.1%}, kappa={k_na:.4f}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Hydrate and annotate judge_calibration_100.jsonl."
    )
    parser.add_argument(
        "--file", type=Path, default=Path("data/processed/judge_calibration_100.jsonl")
    )
    parser.add_argument("--corpus", type=Path, default=Path("data/processed/corpus.jsonl"))
    parser.add_argument("--dev", type=Path, default=Path("data/processed/dev.jsonl"))
    parser.add_argument("--summary", action="store_true", help="Show counts & current kappa")
    parser.add_argument("--export-md", type=Path, default=None, help="Export readable Markdown")
    parser.add_argument("--interactive", action="store_true", help="Interactive terminal labeling")
    parser.add_argument(
        "--auto-abstain",
        action="store_true",
        help="Auto-label explicit `ABSTAIN:` rows as human_faithful=1 in interactive mode",
    )
    args = parser.parse_args()

    console = Console()
    if not args.file.exists():
        console.print(f"[red]Missing {args.file}[/red]")
        return 1

    rows = _load_jsonl(args.file)
    chunks_by_id = {c.chunk_id: f"{c.title}: {c.text}" for c in load_chunks_jsonl(args.corpus)}
    gold_by_qid = {q.id: q.gold_chunk_ids for q in load_questions_jsonl(args.dev)}

    n_abs = sum(1 for r in rows if is_abstention(str(r.get("answer", ""))))
    n_j0 = sum(1 for r in rows if int(r.get("judge_faithful", 1)) == 0)
    n_j1 = len(rows) - n_j0
    n_done = sum(1 for r in rows if r.get("human_faithful") in (0, 1))
    console.print(
        f"Rows: {len(rows)} | Annotated: {n_done} | Abstains: {n_abs} | Judge(1={n_j1}, 0={n_j0})"
    )

    if args.summary:
        _print_kappa_report(rows, console)
        return 0

    if args.export_md is not None:
        md_lines = ["# Judge Calibration Review Sheet", ""]
        for idx, r in enumerate(rows, start=1):
            ctx_blocks = _hydrate_context(r, chunks_by_id, gold_by_qid)
            md_lines.extend(
                [
                    f"## {idx}. `{r['id']}`",
                    f"- **Question:** {r['question']}",
                    f"- **Model Answer:** `{r['answer']}`",
                    f"- **Judge:** `faithful={r['judge_faithful']}` "
                    f"(prob=`{r.get('judge_faithful_prob', 'n/a')}`) | "
                    f"**Human:** `{r.get('human_faithful')}`",
                    "- **Relevant Context Chunks:**",
                ]
            )
            for blk in ctx_blocks or ["*(No cited or gold chunks resolved)*"]:
                md_lines.append(f"  > {blk}")
            md_lines.append("")
        args.export_md.parent.mkdir(parents=True, exist_ok=True)
        args.export_md.write_text("\n".join(md_lines), encoding="utf-8")
        console.print(f"[green]Exported review sheet to {args.export_md}[/green]")
        return 0

    if args.interactive:
        for idx, r in enumerate(rows, start=1):
            if r.get("human_faithful") in (0, 1):
                continue
            ans = str(r.get("answer", ""))
            if args.auto_abstain and is_abstention(ans):
                r["human_faithful"] = 1
                _save_jsonl(args.file, rows)
                continue

            ctx_blocks = _hydrate_context(r, chunks_by_id, gold_by_qid)
            ctx_str = "\n\n".join(ctx_blocks) if ctx_blocks else "(No cited or gold chunks found)"
            console.print(
                Panel(
                    f"[bold]Q:[/bold] {r['question']}\n\n"
                    f"[bold]Answer:[/bold] {ans}\n\n"
                    f"[bold]Context Chunks:[/bold]\n{ctx_str}",
                    title=f"Row {idx}/{len(rows)} — {r['id']}",
                    border_style="cyan",
                )
            )
            choice = Prompt.ask(
                "Is every claim in Answer strictly supported by Context?",
                choices=["1", "0", "s", "q"],
                default="1",
            )
            if choice == "q":
                break
            if choice in ("0", "1"):
                r["human_faithful"] = int(choice)
                _save_jsonl(args.file, rows)

        _print_kappa_report(rows, console)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
