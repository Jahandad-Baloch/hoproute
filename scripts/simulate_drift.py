#!/usr/bin/env python3
"""Simulate production traffic and out-of-distribution (OOD) drift in Arize Phoenix.

Replays `drift_ood.jsonl` (AIR-Bench news queries) alongside sample dev queries into
the running FastAPI serving layer (`http://localhost:8000/query`), generating live span
waterfalls, routing distribution shifts, and embedding drift clusters in Phoenix.

Key entry points: `main()`.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.progress import track
from rich.table import Table


def post_query(url: str, query: str, timeout_s: float = 60.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps({"query": query}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return dict(json.loads(resp.read().decode("utf-8")))


def main() -> int:
    parser = argparse.ArgumentParser(description="Simulate query traffic and drift in Phoenix.")
    parser.add_argument("--url", default="http://localhost:8000/query", help="Serving API endpoint")
    parser.add_argument("--drift-file", type=Path, default=Path("data/processed/drift_ood.jsonl"))
    parser.add_argument("--count", type=int, default=25, help="Number of drift queries to replay")
    args = parser.parse_args()

    console = Console()
    if not args.drift_file.exists():
        console.print(f"[red]Missing {args.drift_file}.[/red]")
        return 1

    queries = [
        json.loads(ln)["question"]
        for ln in args.drift_file.open(encoding="utf-8")
        if ln.strip() and json.loads(ln).get("question")
    ][: args.count]

    console.print(f"[bold]Replaying {len(queries)} OOD news queries into {args.url}...[/bold]")

    route_counts: dict[str, int] = {}
    latencies: list[float] = []

    for q in track(queries, description="Sending live queries to API"):
        try:
            t0 = time.perf_counter()
            resp = post_query(args.url, q)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            route = resp.get("route_selected", "unknown")
            route_counts[route] = route_counts.get(route, 0) + 1
        except Exception as exc:
            console.print(f"[yellow]Query failed: {exc}[/yellow]")

    table = Table(title="Live Traffic Simulation & Routing Summary")
    table.add_column("Route Selected", justify="left")
    table.add_column("Count", justify="right")
    table.add_column("Percentage", justify="right")

    total = sum(route_counts.values()) or 1
    for route, cnt in sorted(route_counts.items(), key=lambda x: x[1], reverse=True):
        table.add_row(route, str(cnt), f"{cnt / total:.1%}")

    console.print(table)
    if latencies:
        p95 = sorted(latencies)[int(0.95 * (len(latencies) - 1))]
        console.print(
            f"p50 Latency: {sorted(latencies)[len(latencies) // 2]:.1f} "
            f"ms | p95 Latency: {p95:.1f} ms"
        )
    console.print("[green]Traces exported to Arize Phoenix at http://localhost:6006[/green]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
