"""Command-line interface for Inference Lab."""

from __future__ import annotations

import argparse
import importlib.metadata
import os
import platform
import socket
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import psutil
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from . import __version__
from .bench import run_benchmark
from .chat import DEFAULT_SYSTEM, Settings, run_chat
from .client import InferenceError, LlamaClient
from .config import (
    DEFAULT_MODEL_KEY,
    LLAMA_TAG,
    MODEL_REGISTRY,
    MODELS_DIR,
    default_server_config,
    find_llama_server,
    get_model_spec,
    resolve_model,
)
from .download import download_llama_cpp, download_model
from .gguf import format_bytes, read_gguf
from .inspect_model import inspect_path
from .kv_cache import demo_requests, memory_comparison, simulate, summarize_demo
from .sampling_lab import run_inspect, run_sweep, run_synthetic
from .server import LlamaServer, ServerError
from .tokenizer import read_text_file, render_demo, run_text
from .wild import DEFAULT_PROMPT as WILD_DEFAULT_PROMPT
from .wild import run_tournament

console = Console()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@contextmanager
def _client_for(
    args: argparse.Namespace,
    *,
    ctx: int = 2048,
    threads: int = 4,
    parallel: int = 1,
    reasoning: str = "auto",
):
    """Yield (client, server, model_path); auto-start a private server if needed."""
    server: LlamaServer | None = None
    client: LlamaClient | None = None
    try:
        base_url = getattr(args, "base_url", None)
        if base_url:
            client = LlamaClient(base_url)
            if not client.health():
                raise RuntimeError(f"No healthy llama-server at {base_url}")
            yield client, None, None
            return

        model_path = resolve_model(getattr(args, "model", None))
        config = default_server_config(
            model_path,
            ctx=ctx,
            threads=threads,
            parallel=parallel,
            port=0,
            reasoning=reasoning,
        )
        console.print(
            f"[dim]starting llama-server · {model_path.name} · "
            f"ctx {ctx} · threads {threads} · slots {parallel}[/]"
        )
        server = LlamaServer(config)
        with console.status("[cyan]loading model…[/]", spinner="dots"):
            server.start()
        client = LlamaClient(server.base_url)
        console.print(f"[dim]server ready at {server.base_url}[/]")
        yield client, server, model_path
    finally:
        if client is not None:
            client.close()
        if server is not None:
            server.stop()


def _port_available(host: str = "127.0.0.1", port: int = 8080) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((host, port))
            return True
        except OSError:
            return False


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "missing"


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def cmd_setup(args: argparse.Namespace) -> int:
    console.print(Panel.fit("[bold]Inference Lab setup[/]", border_style="green"))
    if not args.skip_llama:
        download_llama_cpp(args.tag, force=args.force)
    if not args.skip_model:
        spec = get_model_spec(args.model)
        download_model(spec, force=args.force)

    console.print()
    console.print("[bold]Next steps[/]")
    console.print("  ilab doctor          check the installation")
    console.print("  ilab inspect         read the GGUF file")
    console.print("  ilab chat            start a conversation")
    console.print("  ilab bench           measure prefill/decode")
    console.print("  docs/00-orientation.md")
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    console.print(Panel.fit("[bold]Environment check[/]", border_style="cyan"))
    memory = psutil.virtual_memory()
    table = Table(show_header=False, box=None)
    table.add_column("check", style="bold")
    table.add_column("value")
    table.add_column("status")

    def add(check: str, value: str, ok: bool | None = None) -> None:
        mark = "" if ok is None else ("[green]ok[/]" if ok else "[red]missing[/]")
        table.add_row(check, value, mark)

    add("Python", platform.python_version(), sys.version_info >= (3, 11))
    add("Platform", platform.platform())
    add("CPU", f"{psutil.cpu_count(logical=False)} cores / {psutil.cpu_count()} threads")
    add("RAM", f"{memory.total / 1024**3:.2f} GB total, {memory.available / 1024**3:.2f} GB available")
    add("httpx", _package_version("httpx"), _package_version("httpx") != "missing")
    add("rich", _package_version("rich"), _package_version("rich") != "missing")
    add("numpy", _package_version("numpy"), _package_version("numpy") != "missing")

    server = find_llama_server()
    add("llama-server", str(server) if server else "not found", server is not None)
    if server:
        try:
            result = subprocess.run(
                [str(server), "--version"],
                capture_output=True,
                check=False,
                text=True,
                timeout=20,
            )
            version = (result.stdout or result.stderr).strip().splitlines()[0]
            add("llama.cpp build", version)
        except Exception as exc:
            add("llama.cpp build", f"error: {exc}", False)

    try:
        default_model = resolve_model(DEFAULT_MODEL_KEY)
        gguf = read_gguf(default_model)
        add(
            "default model",
            f"{default_model.name} · {format_bytes(gguf.file_size)} · "
            f"{gguf.parameter_count / 1e9:.2f}B",
            True,
        )
    except Exception as exc:
        add("default model", str(exc), False)

    add("port 8080", "available" if _port_available() else "in use (use --port)", _port_available())
    console.print(table)

    console.print()
    if server and any((MODELS_DIR / spec.filename).exists() for spec in MODEL_REGISTRY.values()):
        console.print("[green]Ready.[/] Try: [bold]ilab chat[/]")
    else:
        console.print("[yellow]Run [bold]ilab setup[/] to download the missing pieces.[/]")
    return 0


def cmd_models(args: argparse.Namespace) -> int:
    table = Table(title="Model registry", header_style="bold")
    table.add_column("key", style="cyan", no_wrap=True)
    table.add_column("model", no_wrap=True)
    table.add_column("size", justify="right", no_wrap=True)
    table.add_column("status", no_wrap=True)
    for key, spec in MODEL_REGISTRY.items():
        path = MODELS_DIR / spec.filename
        status = "[green]downloaded[/]" if path.exists() else "[dim]not downloaded[/]"
        key_label = f"{key} *" if key == DEFAULT_MODEL_KEY else key
        table.add_row(key_label, spec.label, f"{spec.size_mb} MiB", status)
    console.print(table)
    console.print()
    console.print("[bold]Notes[/]")
    for key, spec in MODEL_REGISTRY.items():
        console.print(f"  [cyan]{key}[/] - {spec.notes}")
    console.print("[dim]* default model · download with: ilab download <key>[/]")
    return 0


def cmd_download(args: argparse.Namespace) -> int:
    spec = get_model_spec(args.model)
    download_model(spec, force=args.force)
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    path = resolve_model(args.model)
    inspect_path(
        path,
        ctx=args.ctx,
        show_metadata=args.metadata,
        show_tensors=args.tensors,
        tensor_filter=args.tensor,
        as_json=args.json,
    )
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    model_path = resolve_model(args.model)
    config = default_server_config(
        model_path,
        ctx=args.ctx,
        threads=args.threads,
        parallel=args.parallel,
        port=args.port,
        reasoning=args.reasoning,
    )
    if not _port_available(config.host, config.port):
        console.print(f"[red]Port {config.port} is already in use.[/]")
        return 1

    server = LlamaServer(config)
    console.print(
        Panel.fit(
            f"[bold]{model_path.name}[/]\n"
            f"ctx {args.ctx} · threads {args.threads} · slots {args.parallel}\n"
            f"OpenAI API: {config.base_url}/v1\n"
            f"health: {config.base_url}/health · metrics: {config.base_url}/metrics\n"
            "[dim]Ctrl+C to stop[/]",
            title="llama-server",
            border_style="green",
        )
    )
    try:
        server.start()
        console.print(f"[green]ready[/] · log {server.log_path}")
        while server.process and server.process.poll() is None:
            try:
                import time

                time.sleep(1)
            except KeyboardInterrupt:
                break
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
        console.print("[dim]server stopped[/]")
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    settings = Settings(
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        min_p=args.min_p,
        repeat_penalty=args.repeat_penalty,
        max_tokens=args.max_tokens,
        seed=args.seed,
        thinking=args.think,
    )
    run_chat(
        model_value=args.model,
        base_url=args.base_url,
        ctx=args.ctx,
        threads=args.threads,
        settings=settings,
        system_prompt=args.system,
    )
    return 0


def cmd_tokens(args: argparse.Namespace) -> int:
    with _client_for(args, ctx=args.ctx, threads=args.threads) as (client, _server, _path):
        if args.demo or (not args.text and not args.file):
            render_demo(client)
            return 0
        if args.file:
            path = Path(args.file).expanduser()
            text = read_text_file(path)
        else:
            text = args.text
        run_text(client, text, max_tokens=args.max_tokens)
    return 0


def cmd_sample(args: argparse.Namespace) -> int:
    if args.sample_command == "synthetic":
        run_synthetic()
        return 0
    with _client_for(args, ctx=args.ctx, threads=args.threads) as (client, _server, _path):
        if args.sample_command == "sweep":
            run_sweep(client, args.prompt, max_tokens=args.max_tokens, seed=args.seed)
        else:
            run_inspect(client, args.prompt, top_n=args.top_n, seed=args.seed)
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    suites = ["decode", "prefill", "concurrency"] if args.suite == "all" else [args.suite]
    try:
        concurrency = [int(value) for value in args.concurrency.split(",") if value.strip()]
    except ValueError:
        console.print("[red]--concurrency must look like 1,2,4[/]")
        return 1
    run_benchmark(
        model_value=args.model,
        base_url=args.base_url,
        ctx=args.ctx,
        threads=args.threads,
        runs=args.runs,
        max_tokens=args.max_tokens,
        concurrency=concurrency,
        suites=suites,
        output=Path(args.output) if args.output else None,
        save=not args.no_save,
    )
    return 0


def cmd_kv(args: argparse.Namespace) -> int:
    model_path = resolve_model(args.model)
    gguf = read_gguf(model_path)
    kv = gguf.kv_cache_bytes(ctx=args.ctx, kv_dtype="f16")
    per_token = kv["bytes_per_token_all_layers"]
    budget_bytes = args.budget_mb * 1024**2
    block_bytes = per_token * args.block_size
    capacity_blocks = max(1, int(budget_bytes // block_bytes))

    table = Table(title=f"KV cache · {model_path.name} · ctx {args.ctx:,}", header_style="bold")
    table.add_column("metric", style="bold")
    table.add_column("value", justify="right")
    kv_heads = gguf.arch("attention.head_count_kv", 0)
    if isinstance(kv_heads, list):
        nonzero = sorted({int(value) for value in kv_heads if value})
        kv_head_text = str(nonzero[0]) if len(nonzero) == 1 else "/".join(map(str, nonzero))
    else:
        kv_head_text = str(kv_heads or 0)
    table.add_row("attention layers", f"{kv['attention_layers']} ({kv['global_layers']} global + {kv['sliding_layers']} sliding)")
    table.add_row("KV heads / head_dim", f"{kv_head_text} / {kv['head_dim']}")
    table.add_row("KV bytes / token", format_bytes(per_token))
    table.add_row("naive full-context KV", format_bytes(kv["full_ctx_bytes"]))
    table.add_row("with sliding window", format_bytes(kv["effective_ctx_bytes"]))
    table.add_row("weights + KV", format_bytes(gguf.file_size + kv["effective_ctx_bytes"]))
    table.add_row("simulated pool", f"{capacity_blocks} blocks × {args.block_size} tokens ({args.budget_mb} MiB)")
    console.print(table)

    comparison = memory_comparison(
        kv_bytes_per_token=per_token,
        context=args.ctx,
        concurrent_sequences=args.sequences,
        paged_tokens_per_sequence=args.tokens_per_seq,
        block_size=args.block_size,
    )
    compare_table = Table(title="Naive reservation vs. paged allocation", header_style="bold")
    compare_table.add_column("strategy")
    compare_table.add_column("memory", justify="right")
    compare_table.add_column("note")
    compare_table.add_row(
        "naive (full ctx each)",
        format_bytes(comparison["naive_bytes"]),
        f"{args.sequences} sequences × {args.ctx:,} tokens",
    )
    compare_table.add_row(
        "paged (actual tokens)",
        format_bytes(comparison["paged_bytes"]),
        f"{comparison['paged_blocks']} blocks × {args.block_size} tokens",
    )
    compare_table.add_row(
        "saving",
        f"{comparison['saving_factor']:.1f}×",
        "same live tokens, less reserved memory",
    )
    console.print(compare_table)

    if args.demo:
        snapshots, sequences, _cache = simulate(
            demo_requests(),
            capacity_blocks=min(capacity_blocks, 40),
            block_size=args.block_size,
        )
        timeline = Table(title="Paged KV timeline (one decode step per row)", header_style="bold")
        timeline.add_column("step", justify="right")
        timeline.add_column("active")
        timeline.add_column("waiting")
        timeline.add_column("blocks", justify="right")
        timeline.add_column("live tokens", justify="right")
        timeline.add_column("slot use", justify="right")
        timeline.add_column("events")
        for snapshot in snapshots:
            if (
                snapshot.admitted
                or snapshot.completed
                or snapshot.step % 5 == 0
                or snapshot.step == len(snapshots) - 1
            ):
                events = []
                if snapshot.admitted:
                    events.append("admit " + ",".join(snapshot.admitted))
                if snapshot.completed:
                    events.append("done " + ",".join(snapshot.completed))
                timeline.add_row(
                    str(snapshot.step),
                    ",".join(snapshot.active) or "-",
                    ",".join(snapshot.waiting) or "-",
                    f"{snapshot.used_blocks}/{snapshot.capacity_blocks}",
                    str(snapshot.live_tokens),
                    f"{snapshot.utilization * 100:.0f}%",
                    " · ".join(events) or "",
                )
        console.print(timeline)
        console.print(Panel(summarize_demo(snapshots, sequences), title="simulation summary", border_style="yellow"))

    console.print(
        Panel(
            "[bold]Why paging matters[/]\n"
            "A naive engine reserves max_context KV slots per request. Most requests use a fraction of that.\n"
            "A paged engine allocates fixed-size blocks on demand, so memory scales with real tokens.\n"
            "llama.cpp uses its own KV-cache implementation; this simulator is a learning model, not its code.\n"
            "[dim]Try --budget-mb 64 or --tokens-per-seq 128 to see the trade-off.[/]",
            border_style="cyan",
        )
    )
    return 0


def cmd_wild(args: argparse.Namespace) -> int:
    with _client_for(args, ctx=args.ctx, threads=args.threads) as (client, _server, _path):
        run_tournament(
            client,
            args.prompt or WILD_DEFAULT_PROMPT,
            max_tokens=args.max_tokens,
            seed=args.seed,
            save=not args.no_save,
        )
    return 0


def cmd_labs(args: argparse.Namespace) -> int:
    labs_dir = Path(__file__).resolve().parents[2] / "labs"
    table = Table(title="Standalone labs", header_style="bold")
    table.add_column("file", style="cyan")
    table.add_column("what it teaches")
    if labs_dir.exists():
        for path in sorted(labs_dir.glob("*.py")):
            doc = ""
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
                for line in lines:
                    if line.strip().startswith('"""'):
                        doc = line.strip().strip('"').strip()
                        break
            except OSError:
                pass
            table.add_row(path.name, doc or "(no docstring)")
    console.print(table)
    console.print("[dim]Run one with: .venv\\Scripts\\python labs\\01_http_streaming.py[/]")
    return 0


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ilab",
        description="A hands-on local LLM inference lab (llama.cpp + LFM3).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Start here:\n"
            "  ilab setup      download llama.cpp and the default model\n"
            "  ilab doctor     verify the installation\n"
            "  ilab inspect    read the GGUF file\n"
            "  ilab chat       start a conversation\n"
            "  ilab bench      measure prefill and decode"
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("setup", help="download llama.cpp and the default model")
    p.add_argument("--model", default=DEFAULT_MODEL_KEY, choices=sorted(MODEL_REGISTRY))
    p.add_argument("--tag", default=LLAMA_TAG, help="llama.cpp release tag")
    p.add_argument("--skip-llama", action="store_true")
    p.add_argument("--skip-model", action="store_true")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_setup)

    p = sub.add_parser("doctor", help="check the installation and hardware")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("models", help="list the model registry")
    p.set_defaults(func=cmd_models)

    p = sub.add_parser("download", help="download a model")
    p.add_argument("model", nargs="?", default=DEFAULT_MODEL_KEY, choices=sorted(MODEL_REGISTRY))
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_download)

    p = sub.add_parser("inspect", help="inspect a GGUF file")
    p.add_argument("--model", default=None)
    p.add_argument("--ctx", type=int, default=None, help="context length for the KV estimate")
    p.add_argument("--metadata", action="store_true", help="show all metadata")
    p.add_argument("--tensors", action="store_true", help="show every tensor")
    p.add_argument("--tensor", default=None, help="filter tensors by name")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_inspect)

    p = sub.add_parser("serve", help="run llama-server in the foreground")
    p.add_argument("--model", default=None)
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--ctx", type=int, default=8192)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--parallel", type=int, default=1, help="number of server slots")
    p.add_argument("--reasoning", choices=["auto", "on", "off"], default="auto")
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("chat", help="streaming chat REPL")
    p.add_argument("--model", default=None)
    p.add_argument("--base-url", default=None)
    p.add_argument("--ctx", type=int, default=8192)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--system", default=DEFAULT_SYSTEM)
    p.add_argument("--think", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--min-p", type=float, default=0.05)
    p.add_argument("--repeat-penalty", type=float, default=1.1)
    p.add_argument("--seed", type=int, default=None)
    p.set_defaults(func=cmd_chat)

    p = sub.add_parser("tokens", help="token-by-token breakdown")
    p.add_argument("text", nargs="?", default=None)
    p.add_argument("--file", default=None)
    p.add_argument("--demo", action="store_true")
    p.add_argument("--model", default=None)
    p.add_argument("--base-url", default=None)
    p.add_argument("--ctx", type=int, default=2048)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--max-tokens", type=int, default=200, help="max tokens to display")
    p.set_defaults(func=cmd_tokens)

    p = sub.add_parser("sample", help="sampling experiments")
    sample_sub = p.add_subparsers(dest="sample_command", required=True)

    s = sample_sub.add_parser("synthetic", help="no model: see how filters reshape a toy distribution")
    s.set_defaults(func=cmd_sample, model=None, base_url=None, ctx=2048, threads=4)

    s = sample_sub.add_parser("sweep", help="compare sampling settings on one prompt")
    s.add_argument("prompt")
    s.add_argument("--model", default=None)
    s.add_argument("--base-url", default=None)
    s.add_argument("--ctx", type=int, default=4096)
    s.add_argument("--threads", type=int, default=4)
    s.add_argument("--max-tokens", type=int, default=64)
    s.add_argument("--seed", type=int, default=1234)
    s.set_defaults(func=cmd_sample)

    s = sample_sub.add_parser("inspect", help="show the next-token distribution")
    s.add_argument("prompt")
    s.add_argument("--model", default=None)
    s.add_argument("--base-url", default=None)
    s.add_argument("--ctx", type=int, default=2048)
    s.add_argument("--threads", type=int, default=4)
    s.add_argument("--top-n", type=int, default=20)
    s.add_argument("--seed", type=int, default=42)
    s.set_defaults(func=cmd_sample)

    p = sub.add_parser("bench", help="benchmark decode, prefill, and concurrency")
    p.add_argument("--model", default=None)
    p.add_argument("--base-url", default=None)
    p.add_argument("--ctx", type=int, default=16384)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--runs", type=int, default=2)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--concurrency", default="1,2,4")
    p.add_argument("--suite", choices=["all", "decode", "prefill", "concurrency"], default="all")
    p.add_argument("--output", default=None)
    p.add_argument("--no-save", action="store_true")
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("kv", help="KV-cache estimate and paged-cache simulator")
    p.add_argument("--model", default=None)
    p.add_argument("--ctx", type=int, default=8192)
    p.add_argument("--block-size", type=int, default=16)
    p.add_argument("--budget-mb", type=int, default=256)
    p.add_argument("--sequences", type=int, default=4)
    p.add_argument("--tokens-per-seq", type=int, default=512)
    p.add_argument("--demo", action="store_true")
    p.set_defaults(func=cmd_kv)

    p = sub.add_parser("wild", help="sampling-chaos tournament: one prompt, six unhinged personas")
    p.add_argument("prompt", nargs="?", default=None, help="defaults to a toaster story")
    p.add_argument("--model", default=None)
    p.add_argument("--base-url", default=None)
    p.add_argument("--ctx", type=int, default=2048)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--seed", type=int, default=None, help="same seed for every contestant")
    p.add_argument("--no-save", action="store_true")
    p.set_defaults(func=cmd_wild)

    p = sub.add_parser("labs", help="list the standalone lab scripts")
    p.set_defaults(func=cmd_labs)

    return parser


def _force_utf8() -> None:
    """Make captured/piped output UTF-8 so symbols survive on Windows."""
    for stream in (sys.stdout, sys.stderr):
        if stream is None:
            continue
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except (AttributeError, OSError, ValueError):
            continue


def main(argv: list[str] | None = None) -> int:
    _force_utf8()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:
        console.print("\n[dim]stopped[/]")
        return 130
    except (FileNotFoundError, ServerError, InferenceError, RuntimeError, ValueError) as exc:
        console.print(f"[red]{exc}[/]")
        if os.environ.get("ILAB_DEBUG"):
            raise
        return 1
    except Exception as exc:
        console.print(f"[red]Unexpected error:[/] {exc}")
        if os.environ.get("ILAB_DEBUG"):
            raise
        console.print("[dim]Re-run with ILAB_DEBUG=1 for a traceback.[/]")
        return 1


if __name__ == "__main__":
    sys.exit(main())
