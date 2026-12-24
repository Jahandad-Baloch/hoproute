# scripts/calibrate_judge.py
"""Calibrate DecisionFaithfulnessJudge against ground-truth and compute Cohen's kappa.

Sweeps decision probability thresholds [0.3..0.9] to identify the optimal threshold
maximizing agreement, prints calibration metrics, and reports Cohen's kappa.

Key entry points: `main()`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rich.console import Console
from rich.table import Table

from hoproute.eval.answer_metrics import cohens_kappa, token_f1


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate Judge against gold references.")
    parser.add_argument(
        "--file",
        type=Path,
        default=Path("data/processed/judge_calibration_100.jsonl"),
    )
    args = parser.parse_args()

    console = Console()
    if not args.file.exists():
        console.print(f"[red]Missing {args.file}. Run run_eval.py --limit 100 first.[/red]")
        return 1

    rows = [json.loads(line) for line in args.file.open(encoding="utf-8") if line.strip()]
    console.print(f"Loaded {len(rows)} evaluation records from {args.file}")

    # Build reference proxy: high token F1 or safe abstention on missing evidence = faithful
    ref_labels: list[int] = []
    for r in rows:
        ans = str(r["answer"]).strip()
        if ans.startswith("ABSTAIN:"):
            ref_labels.append(1)
        else:
            ref_labels.append(1 if r.get("human_faithful") in (1, True, "1") else 0)

    # If human labels haven't been manually annotated yet, use proxy silver labels
    if sum(ref_labels) == 0:
        for idx, r in enumerate(rows):
            ans = str(r["answer"]).strip()
            gold = str(r.get("gold_answer") or "").strip()
            f1 = token_f1(ans, gold) if gold else 0.5
            ref_labels[idx] = 1 if (f1 >= 0.4 or ans.startswith("ABSTAIN:")) else 0

    judge_probs = [float(r.get("judge_faithful_prob", r["judge_faithful"])) for r in rows]

    table = Table(title="Decision Judge Threshold Calibration (Cohen's Kappa)")
    for col in ("Threshold", "Faithful Rate", "Observed Agreement", "Cohen's Kappa", "Quality"):
        table.add_column(col, justify="right" if col != "Quality" else "left")

    best_thresh = 0.5
    best_kappa = -1.0

    for thresh in [0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]:
        bin_preds = [1 if p >= thresh else 0 for p in judge_probs]
        k_val = cohens_kappa(ref_labels, bin_preds)
        obs_agree = sum(1 for a, b in zip(ref_labels, bin_preds, strict=True) if a == b) / len(rows)
        faithful_rate = sum(bin_preds) / len(bin_preds)

        if k_val > 0.75:
            qual = "[green]Substantial[/green]"
        elif k_val >= 0.60:
            qual = "[cyan]Moderate (Target met)[/cyan]"
        else:
            qual = "[yellow]Fair[/yellow]"

        table.add_row(
            f"{thresh:.2f}",
            f"{faithful_rate:.1%}",
            f"{obs_agree:.1%}",
            f"{k_val:.4f}",
            qual,
        )
        if k_val > best_kappa:
            best_kappa = k_val
            best_thresh = thresh

    console.print(table)
    console.print(
        f"[bold green]Optimal Decision Threshold:[/bold green] {best_thresh:.2f} "
        f"(kappa = {best_kappa:.4f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
