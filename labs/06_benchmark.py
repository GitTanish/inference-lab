"""Lab 06 - Read a benchmark and analyze the metrics.

By default, this reads the newest JSON report in data/benchmarks/ and prints a
compact analysis. With --run, it runs a small benchmark first.

Run:
    .venv\\Scripts\\python labs\\06_benchmark.py
    .venv\\Scripts\\python labs\\06_benchmark.py --run
    .venv\\Scripts\\python labs\\06_benchmark.py --file data\\benchmarks\\bench-....json

What to look for:
    * prefill tok/s vs. decode tok/s,
    * TTFT vs. prompt length,
    * aggregate throughput vs. concurrency,
    * whether the report includes enough context to reproduce it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rich.console import Console
from rich.table import Table

from inference_lab.bench import run_benchmark
from inference_lab.config import BENCH_DIR

console = Console()


def latest_report() -> Path | None:
    files = sorted(BENCH_DIR.glob("bench-*.json"))
    return files[-1] if files else None


def analyze(path: Path) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    env = data.get("environment", {})
    server = data.get("server", {})
    console.print(
        f"[bold]{data.get('model', 'unknown model')}[/]\n"
        f"{env.get('platform', '')} · {env.get('physical_cores')} cores / "
        f"{env.get('cpu_count')} threads · {env.get('ram_gb')} GB RAM\n"
        f"llama.cpp {env.get('llama_cpp_tag', '?')} · "
        f"server {server.get('ctx', '?')} ctx / {server.get('parallel', '?')} slots\n"
        f"peak RSS: {data.get('peak_rss_mb', 0):.0f} MB"
    )

    rows = data.get("rows", [])
    table = Table(
        title=f"report: {path.name}",
        caption="rates in tokens/second; time is total, or median for concurrency",
        header_style="bold",
    )
    table.add_column("workload", no_wrap=True)
    table.add_column("prompt", justify="right", no_wrap=True)
    table.add_column("out", justify="right", no_wrap=True)
    table.add_column("TTFT", justify="right", no_wrap=True)
    table.add_column("pref/s", justify="right", no_wrap=True)
    table.add_column("dec/s", justify="right", no_wrap=True)
    table.add_column("e2e/s", justify="right", no_wrap=True)
    table.add_column("time", justify="right", no_wrap=True)
    for row in rows:
        suite = row.get("suite", "")
        name = row.get("name", "")
        if suite == "prefill":
            workload = f"prefill {name.replace(' tokens', '')}"
        elif suite == "concurrency":
            workload = f"concurrency {name.replace(' concurrent', '')}"
        else:
            workload = f"{suite} {name}".strip()
        table.add_row(
            workload,
            str(row.get("prompt_tokens", 0)),
            str(row.get("completion_tokens", 0)),
            _ms(row.get("ttft_ms")),
            _rate(row.get("prefill_tps")),
            _rate(row.get("decode_tps")),
            _rate(row.get("e2e_tps")),
            _ms(row.get("latency_ms")),
        )
    console.print(table)

    prefill = [row for row in rows if row.get("suite") == "prefill"]
    decode = [row for row in rows if row.get("suite") == "decode"]
    concurrency = [row for row in rows if row.get("suite") == "concurrency"]

    if prefill:
        avg = sum(row["prefill_tps"] for row in prefill if row.get("prefill_tps")) / max(
            1, sum(1 for row in prefill if row.get("prefill_tps"))
        )
        console.print(f"\n[bold]Prefill[/] average: {avg:.1f} prompt tok/s")
        console.print(
            "[dim]Prefill should be roughly flat as prompt length grows, unless "
            "attention or memory pressure starts to dominate.[/]"
        )
    if decode:
        avg = sum(row["decode_tps"] for row in decode if row.get("decode_tps")) / max(
            1, sum(1 for row in decode if row.get("decode_tps"))
        )
        console.print(f"[bold]Decode[/] average: {avg:.1f} output tok/s")
    if concurrency:
        baseline = next(
            (row["e2e_tps"] for row in concurrency if row["extra"].get("level") == 1),
            None,
        )
        console.print("\n[bold]Scaling[/]")
        for row in concurrency:
            level = row["extra"].get("level")
            aggregate = row.get("e2e_tps") or 0
            speedup = aggregate / baseline if baseline else 0
            console.print(
                f"  {level} concurrent: {aggregate:.1f} aggregate tok/s "
                f"({speedup:.2f}x), median latency {_ms(row.get('latency_ms'))}"
            )
        console.print(
            "[dim]Aggregate throughput can rise while per-request latency worsens. "
            "That is the batching trade-off.[/]"
        )


def _ms(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.0f}ms" if value < 1000 else f"{value / 1000:.2f}s"


def _rate(value: float | None) -> str:
    return "-" if value is None else f"{value:.1f}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="run a small benchmark first")
    parser.add_argument("--file", default=None)
    args = parser.parse_args()

    if args.run:
        console.print("[bold]Running a small benchmark...[/]")
        run_benchmark(
            ctx=8192,
            threads=4,
            runs=1,
            max_tokens=32,
            concurrency=[1, 2],
            suites=["decode", "prefill", "concurrency"],
            save=True,
        )
        path = latest_report()
        if path is None:
            console.print("[red]The benchmark did not produce a report file.[/]")
            return 1
        console.print(f"[dim]report: {path}[/]")
    elif args.file:
        path = Path(args.file)
    else:
        path = latest_report()
        if path is None:
            console.print(
                "[yellow]No benchmark reports found.[/] Run `ilab bench` or "
                "`python labs/06_benchmark.py --run` first."
            )
            return 1

    analyze(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
