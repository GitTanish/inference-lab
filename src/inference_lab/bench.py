"""Benchmark suites: decode, prefill, and concurrency.

Two different bottlenecks:

* Prefill processes the whole prompt in parallel. It is compute-bound and its
  throughput is reported in prompt tokens/second.
* Decode generates one token at a time. It is memory-bandwidth-bound and its
  throughput is reported in output tokens/second.

Concurrency adds batching and contention. On a 2-core CPU, more concurrent
requests usually lower per-request speed while raising aggregate throughput -
until the cores saturate.
"""

from __future__ import annotations

import contextlib
import json
import platform
import statistics
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import psutil
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .client import InferenceError, LlamaClient
from .config import (
    BENCH_DIR,
    LLAMA_TAG,
    ServerConfig,
    default_server_config,
    find_llama_server,
    resolve_model,
)
from .gguf import format_bytes, read_gguf
from .metrics import ProcessSampler, format_ms, format_rate
from .server import LlamaServer

console = Console()

DECODE_PROMPT = (
    "Explain what a CPU cache is, in simple terms, for someone who has never "
    "studied computer architecture."
)

PREFILL_FILLER = (
    "The quick brown fox jumps over the lazy dog. "
    "A local language model turns text into tokens, then predicts one token at a time. "
    "Prefill processes the prompt in parallel; decode generates the answer serially. "
)


@dataclass
class BenchRow:
    suite: str
    name: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    ttft_ms: float | None = None
    prefill_ms: float | None = None
    prefill_tps: float | None = None
    decode_tps: float | None = None
    e2e_tps: float | None = None
    latency_ms: float | None = None
    rss_mb: float | None = None
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class BenchReport:
    timestamp: str
    model: str
    model_path: str
    environment: dict[str, Any]
    server: dict[str, Any]
    rows: list[BenchRow]
    peak_rss_mb: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "model": self.model,
            "model_path": self.model_path,
            "environment": self.environment,
            "server": self.server,
            "peak_rss_mb": self.peak_rss_mb,
            "rows": [asdict(row) for row in self.rows],
        }

    def save(self, path: Path | None = None) -> Path:
        path = path or BENCH_DIR / f"bench-{self.timestamp.replace(':', '-')}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path


def environment_info() -> dict[str, Any]:
    memory = psutil.virtual_memory()
    info = {
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": psutil.cpu_count(logical=True),
        "physical_cores": psutil.cpu_count(logical=False),
        "ram_gb": round(memory.total / 1024**3, 2),
        "python": platform.python_version(),
        "llama_cpp_tag": LLAMA_TAG,
    }
    try:
        server = find_llama_server()
        if server:
            result = subprocess.run(
                [str(server), "--version"],
                capture_output=True,
                check=False,
                text=True,
                timeout=20,
            )
            info["llama_cpp_version"] = (result.stdout or result.stderr).strip().splitlines()[0]
    except (OSError, subprocess.SubprocessError, IndexError):
        pass
    return info


def _warmup(client: LlamaClient, *, thinking: bool = False) -> None:
    with contextlib.suppress(InferenceError):
        client.chat(
            [{"role": "user", "content": "Say hello."}],
            max_tokens=8,
            temperature=0.0,
            chat_template_kwargs={"enable_thinking": thinking},
        )


def bench_decode(
    client: LlamaClient,
    *,
    runs: int = 2,
    max_tokens: int = 128,
    seed: int = 1234,
) -> list[BenchRow]:
    """Measure generation-only throughput with a short prompt."""
    rows: list[BenchRow] = []
    for run in range(runs):
        stream = client.stream_chat(
            [{"role": "user", "content": DECODE_PROMPT}],
            max_tokens=max_tokens,
            temperature=0.1,
            top_p=0.95,
            top_k=50,
            min_p=0.05,
            repeat_penalty=1.1,
            seed=seed + run,
            chat_template_kwargs={"enable_thinking": False},
        )
        for _ in stream:
            pass
        stats = stream.stats
        if stats is None:
            continue
        rows.append(
            BenchRow(
                suite="decode",
                name=f"run {run + 1}",
                prompt_tokens=stats.prompt_tokens,
                completion_tokens=stats.completion_tokens,
                ttft_ms=stats.ttft_ms,
                prefill_ms=stats.prefill_ms,
                prefill_tps=stats.prefill_tps,
                decode_tps=stats.decode_tps,
                e2e_tps=stats.e2e_tps,
                latency_ms=stats.total_ms,
                notes="streaming, thinking off",
            )
        )
    return rows


def _prompt_with_tokens(client: LlamaClient, target: int) -> str:
    """Build a prompt close to the requested token count."""
    # A rough estimate first, then refine with the real tokenizer.
    repeats = max(1, target // 30 + 1)
    text = PREFILL_FILLER * repeats
    tokens = client.tokenize(text, add_special=False)
    if len(tokens) > target:
        text = client.detokenize(tokens[:target])
    return text


def bench_prefill(
    client: LlamaClient,
    *,
    ctx: int,
    lengths: list[int] | None = None,
    runs: int = 1,
) -> list[BenchRow]:
    """Measure prompt-processing throughput at several prompt sizes."""
    if lengths is None:
        max_length = min(2048, max(128, ctx - 128))
        lengths = [length for length in (128, 512, 1024, 2048) if length <= max_length]

    rows: list[BenchRow] = []
    for target in lengths:
        prompt = _prompt_with_tokens(client, target)
        for run in range(runs):
            result = client.completion(
                prompt,
                n_predict=1,
                temperature=0.0,
                top_k=0,
                top_p=1.0,
                min_p=0.0,
                repeat_penalty=1.0,
                cache_prompt=False,
            )
            stats = result.stats
            if stats is None:
                continue
            rows.append(
                BenchRow(
                    suite="prefill",
                    name=f"~{target} tokens",
                    prompt_tokens=stats.prompt_tokens,
                    completion_tokens=1,
                    prefill_ms=stats.prefill_ms,
                    prefill_tps=stats.prefill_tps,
                    latency_ms=stats.total_ms,
                    notes="raw /completion, cache_prompt=false",
                    extra={"requested_tokens": target, "run": run + 1},
                )
            )
    return rows


def _one_concurrent_request(
    base_url: str,
    worker: int,
    max_tokens: int,
    seed: int,
) -> dict[str, Any]:
    client = LlamaClient(base_url)
    try:
        prompt = (
            f"You are request number {worker}. "
            "Write a short, original paragraph about the number of stars in the sky."
        )
        stream = client.stream_chat(
            [{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=0.1,
            top_p=0.95,
            top_k=50,
            min_p=0.05,
            repeat_penalty=1.1,
            seed=seed + worker,
            chat_template_kwargs={"enable_thinking": False},
        )
        for _ in stream:
            pass
        stats = stream.stats
        return {
            "worker": worker,
            "latency_ms": stats.total_ms if stats else 0.0,
            "ttft_ms": stats.ttft_ms if stats else None,
            "completion_tokens": stats.completion_tokens if stats else 0,
            "prompt_tokens": stats.prompt_tokens if stats else 0,
            "decode_tps": stats.decode_tps if stats else None,
        }
    finally:
        client.close()


def bench_concurrency(
    client: LlamaClient,
    *,
    levels: list[int],
    max_tokens: int = 64,
    seed: int = 42,
) -> list[BenchRow]:
    """Send N requests at once and measure aggregate throughput."""
    rows: list[BenchRow] = []
    for level in levels:
        started = time.perf_counter()
        results: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=level) as executor:
            futures = [
                executor.submit(
                    _one_concurrent_request,
                    client.base_url,
                    worker,
                    max_tokens,
                    seed,
                )
                for worker in range(level)
            ]
            for future in as_completed(futures):
                results.append(future.result())
        wall_ms = (time.perf_counter() - started) * 1000
        total_tokens = sum(result["completion_tokens"] for result in results)
        latencies = [result["latency_ms"] for result in results]
        ttfts = [result["ttft_ms"] for result in results if result["ttft_ms"]]
        decode_rates = [result["decode_tps"] for result in results if result["decode_tps"]]

        rows.append(
            BenchRow(
                suite="concurrency",
                name=f"{level} concurrent",
                prompt_tokens=sum(result["prompt_tokens"] for result in results),
                completion_tokens=total_tokens,
                ttft_ms=statistics.fmean(ttfts) if ttfts else None,
                decode_tps=statistics.fmean(decode_rates) if decode_rates else None,
                e2e_tps=total_tokens / (wall_ms / 1000) if wall_ms else None,
                latency_ms=statistics.median(latencies) if latencies else None,
                notes=f"wall {wall_ms / 1000:.2f}s, median per-request latency",
                extra={
                    "level": level,
                    "wall_ms": wall_ms,
                    "per_request_latency_ms": latencies,
                    "per_request_decode_tps": decode_rates,
                },
            )
        )
    return rows


def run_benchmark(
    *,
    model_value: str | None = None,
    base_url: str | None = None,
    ctx: int = 16384,
    threads: int = 4,
    runs: int = 2,
    max_tokens: int = 128,
    concurrency: list[int] | None = None,
    suites: list[str] | None = None,
    output: Path | None = None,
    save: bool = True,
) -> BenchReport:
    suites = suites or ["decode", "prefill", "concurrency"]
    concurrency = concurrency or [1, 2, 4]
    model_path = resolve_model(model_value)
    parallel = max(concurrency) if "concurrency" in suites else 1

    gguf = read_gguf(model_path)
    kv = gguf.kv_cache_bytes(ctx=ctx, kv_dtype="f16")
    model_label = str(gguf.get("general.name") or model_path.stem)

    server: LlamaServer | None = None
    client: LlamaClient | None = None
    rows: list[BenchRow] = []
    peak_rss: float | None = None

    try:
        if base_url:
            client = LlamaClient(base_url)
            if not client.health():
                raise RuntimeError(f"No healthy llama-server at {base_url}")
            server_description = {"base_url": base_url, "reused": True}
        else:
            config: ServerConfig = default_server_config(
                model_path,
                ctx=ctx,
                threads=threads,
                parallel=parallel,
                port=0,
            )
            console.print(
                f"[dim]loading {model_path.name} · ctx {ctx} · threads {threads} · slots {parallel}[/]"
            )
            server = LlamaServer(config)
            with console.status("[cyan]starting llama-server…[/]", spinner="dots"):
                server.start()
            client = LlamaClient(server.base_url)
            server_description = {
                "base_url": server.base_url,
                "ctx": ctx,
                "ctx_per_slot": ctx // max(parallel, 1),
                "threads": threads,
                "parallel": parallel,
                "rss_after_load_mb": server.rss_mb(),
                "kv_estimate_mb": kv["effective_ctx_bytes"] / 1024**2,
            }

        assert client is not None
        _warmup(client)

        sampler = ProcessSampler(server.pid if server else None)
        with sampler:
            if "decode" in suites:
                console.print("[bold]decode[/] - one token at a time")
                rows.extend(bench_decode(client, runs=runs, max_tokens=max_tokens))
            if "prefill" in suites:
                console.print("[bold]prefill[/] - process the whole prompt")
                rows.extend(bench_prefill(client, ctx=ctx // max(parallel, 1), runs=1))
            if "concurrency" in suites:
                console.print("[bold]concurrency[/] - N requests at once")
                rows.extend(
                    bench_concurrency(client, levels=concurrency, max_tokens=min(64, max_tokens))
                )
            peak_rss = sampler.peak_rss_mb

        report = BenchReport(
            timestamp=datetime.now().strftime("%Y%m%d-%H%M%S"),
            model=model_label,
            model_path=str(model_path),
            environment=environment_info(),
            server=server_description,
            rows=rows,
            peak_rss_mb=peak_rss,
        )
        _print_report(report, kv)
        if save:
            path = report.save(output)
            console.print(f"[dim]saved {path}[/]")
        return report

    finally:
        if client is not None:
            client.close()
        if server is not None:
            server.stop()


def _print_report(report: BenchReport, kv: dict[str, Any]) -> None:
    console.print()
    console.print(
        Panel.fit(
            f"[bold]{report.model}[/] · {report.environment.get('processor', 'CPU')}\n"
            f"{report.environment.get('physical_cores')} cores / "
            f"{report.environment.get('cpu_count')} threads · "
            f"{report.environment.get('ram_gb')} GB RAM\n"
            f"KV estimate at this context: {format_bytes(kv['effective_ctx_bytes'])} "
            f"({kv['global_layers']} global + {kv['sliding_layers']} sliding attention layers)",
            border_style="cyan",
        )
    )

    for suite in ("decode", "prefill", "concurrency"):
        rows = [row for row in report.rows if row.suite == suite]
        if not rows:
            continue
        table = Table(title=suite, header_style="bold", show_lines=False)
        if suite == "decode":
            table.add_column("run")
            table.add_column("prompt", justify="right")
            table.add_column("output", justify="right")
            table.add_column("TTFT", justify="right")
            table.add_column("decode tok/s", justify="right", style="green")
            table.add_column("e2e tok/s", justify="right")
            table.add_column("total", justify="right")
            for row in rows:
                table.add_row(
                    row.name,
                    str(row.prompt_tokens),
                    str(row.completion_tokens),
                    format_ms(row.ttft_ms),
                    format_rate(row.decode_tps),
                    format_rate(row.e2e_tps),
                    format_ms(row.latency_ms),
                )
        elif suite == "prefill":
            table.add_column("prompt")
            table.add_column("tokens", justify="right")
            table.add_column("prefill ms", justify="right")
            table.add_column("prefill tok/s", justify="right", style="magenta")
            for row in rows:
                table.add_row(
                    row.name,
                    str(row.prompt_tokens),
                    format_ms(row.prefill_ms),
                    format_rate(row.prefill_tps),
                )
        else:
            table.add_column("level")
            table.add_column("requests", justify="right")
            table.add_column("output tokens", justify="right")
            table.add_column("aggregate tok/s", justify="right", style="green")
            table.add_column("mean TTFT", justify="right")
            table.add_column("median latency", justify="right")
            baseline = next(
                (row.e2e_tps for row in rows if row.extra.get("level") == 1 and row.e2e_tps),
                None,
            )
            for row in rows:
                level = row.extra.get("level")
                aggregate = row.e2e_tps
                speedup = f" ({aggregate / baseline:.2f}x)" if baseline and aggregate else ""
                table.add_row(
                    row.name,
                    str(level),
                    str(row.completion_tokens),
                    f"{format_rate(aggregate)}{speedup}",
                    format_ms(row.ttft_ms),
                    format_ms(row.latency_ms),
                )
        console.print(table)

    if report.peak_rss_mb:
        console.print(f"[dim]peak server RSS: {report.peak_rss_mb:.0f} MB[/]")

    console.print(
        Panel(
            "[bold]What to notice[/]\n"
            "• Decode speed is roughly flat per token; it is limited by memory bandwidth.\n"
            "• Prefill throughput is much higher per token because the prompt is processed in parallel.\n"
            "• Concurrency raises aggregate throughput only until the CPU cores saturate; "
            "per-request latency usually gets worse.\n"
            "• Compare TTFT (prefill + queueing) with decode tok/s (generation).",
            border_style="yellow",
        )
    )
