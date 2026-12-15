"""Readable reports from a GGUF file.

The goal is to make the model file feel less magical: show its metadata, its
quantization mix, its layer types, and a first-principles KV-cache estimate.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .gguf import (
    GGUFFile,
    format_bytes,
    format_count,
    read_gguf,
)

console = Console()


def layer_map(gguf: GGUFFile) -> list[dict[str, Any]]:
    block_count = int(gguf.arch("block_count", 0) or 0)
    kv_heads = gguf.arch("attention.head_count_kv", 0)
    if not isinstance(kv_heads, list):
        kv_heads = [int(kv_heads or 0)] * block_count
    pattern = gguf.arch("attention.sliding_window_pattern", [])
    if not isinstance(pattern, list):
        pattern = []

    rows = []
    for layer in range(block_count):
        heads = int(kv_heads[layer]) if layer < len(kv_heads) else 0
        if heads <= 0:
            kind = "conv"
        elif layer < len(pattern) and pattern[layer]:
            kind = "sliding"
        else:
            kind = "full"
        rows.append({"layer": layer, "kind": kind, "kv_heads": heads})
    return rows


def build_summary(gguf: GGUFFile, ctx: int) -> dict[str, Any]:
    kv = gguf.kv_cache_bytes(ctx=ctx, kv_dtype="f16")
    max_ctx = int(gguf.arch("context_length", ctx) or ctx)
    kv_max = gguf.kv_cache_bytes(ctx=max_ctx, kv_dtype="f16")
    layers = layer_map(gguf)
    return {
        "path": str(gguf.path),
        "name": gguf.get("general.name", gguf.path.stem),
        "architecture": gguf.architecture,
        "file_size": gguf.file_size,
        "file_size_human": format_bytes(gguf.file_size),
        "params": gguf.parameter_count,
        "params_human": format_count(gguf.parameter_count),
        "bits_per_weight": gguf.bits_per_weight,
        "tensor_count": gguf.tensor_count,
        "gguf_version": gguf.version,
        "context_length": max_ctx,
        "embedding_length": gguf.arch("embedding_length"),
        "block_count": gguf.arch("block_count"),
        "head_count": gguf.arch("attention.head_count"),
        "head_count_kv": gguf.arch("attention.head_count_kv"),
        "head_dim": gguf.arch("attention.key_length"),
        "sliding_window": gguf.arch("attention.sliding_window"),
        "conv_cache": gguf.arch("shortconv.l_cache"),
        "vocab_size": len(gguf.get("tokenizer.ggml.tokens", []) or []),
        "chat_template": bool(gguf.get("tokenizer.chat_template")),
        "kv": kv,
        "kv_max": kv_max,
        "kv_ctx": ctx,
        "layers": layers,
        "quant": [
            {
                "type": type_name,
                "tensors": tensors,
                "params": params,
                "bytes": size,
                "bits_per_weight": size * 8 / params if params else 0,
            }
            for type_name, tensors, params, size in gguf.type_breakdown()
        ],
    }


def print_summary(gguf: GGUFFile, ctx: int, *, show_metadata: bool = False, show_tensors: bool = False, tensor_filter: str | None = None) -> dict[str, Any]:
    summary = build_summary(gguf, ctx)
    kv = summary["kv"]

    console.print(
        Panel.fit(
            f"[bold]{summary['name']}[/]  ·  [cyan]{summary['architecture']}[/]\n"
            f"{summary['params_human']} parameters  ·  {summary['file_size_human']} on disk  ·  "
            f"{summary['bits_per_weight']:.2f} bits/weight\n"
            f"{summary['tensor_count']} tensors  ·  tokenizer vocab {summary['vocab_size']:,}  ·  "
            f"trained context {summary['context_length']:,}",
            title="GGUF",
            border_style="cyan",
        )
    )

    # Layer map ---------------------------------------------------------
    counts = {"conv": 0, "sliding": 0, "full": 0}
    for row in summary["layers"]:
        counts[row["kind"]] += 1
    console.print(
        f"[bold]Architecture[/]  embedding {summary['embedding_length']} · "
        f"{summary['block_count']} layers · {counts['conv']} conv + "
        f"{counts['sliding']} sliding attention + {counts['full']} full attention"
    )
    if summary["head_count"]:
        console.print(
            f"[bold]Attention[/]  {summary['head_count']} query heads · "
            f"{_kv_head_summary(summary['head_count_kv'])} KV heads · head_dim {summary['head_dim']}"
        )
    if summary["sliding_window"]:
        console.print(f"[bold]Sliding window[/]  {summary['sliding_window']} tokens")
    if summary["conv_cache"]:
        console.print(f"[bold]Convolution state[/]  {summary['conv_cache']} cached timesteps")

    layer_table = Table(show_header=False, box=None, padding=(0, 1))
    for _ in range(6):
        layer_table.add_column(justify="center")
    cells = []
    style = {"conv": "dim", "sliding": "yellow", "full": "green"}
    short = {"conv": "conv", "sliding": "slide", "full": "full"}
    for row in summary["layers"]:
        cells.append(f"[{style[row['kind']]}]L{row['layer']} {short[row['kind']]}[/]")
    for index in range(0, len(cells), 6):
        layer_table.add_row(*cells[index : index + 6])
    console.print(layer_table)
    console.print("[dim]conv layers keep no KV cache; sliding layers keep only a small window[/]")

    # Quantization ------------------------------------------------------
    quant_table = Table(title="Quantization mix", header_style="bold")
    quant_table.add_column("type")
    quant_table.add_column("tensors", justify="right")
    quant_table.add_column("parameters", justify="right")
    quant_table.add_column("size", justify="right")
    quant_table.add_column("bits/weight", justify="right")
    for row in summary["quant"]:
        quant_table.add_row(
            row["type"],
            str(row["tensors"]),
            format_count(row["params"]),
            format_bytes(row["bytes"]),
            f"{row['bits_per_weight']:.2f}",
        )
    console.print(quant_table)

    # KV cache ----------------------------------------------------------
    kv_table = Table(title=f"KV cache at {ctx:,} tokens", header_style="bold")
    kv_table.add_column("", style="bold")
    kv_table.add_column("value", justify="right")
    kv_table.add_row("attention layers", str(kv["attention_layers"]))
    kv_table.add_row("global + sliding", f"{kv['global_layers']} + {kv['sliding_layers']}")
    kv_table.add_row("KV heads per attention layer", str(_kv_head_summary(summary["head_count_kv"])))
    kv_table.add_row("bytes / token (all layers)", f"{kv['bytes_per_token_all_layers'] / 1024:.1f} KiB")
    kv_table.add_row("naive full-context KV", format_bytes(kv["full_ctx_bytes"]))
    kv_table.add_row("with sliding windows", format_bytes(kv["effective_ctx_bytes"]))
    kv_table.add_row("weights + KV", format_bytes(gguf.file_size + kv["effective_ctx_bytes"]))
    kv_table.add_row("at max context", format_bytes(summary["kv_max"]["effective_ctx_bytes"]))
    console.print(kv_table)
    console.print(
        "[dim]Comparison: the naive cache assumes every layer keeps the full context. "
        "LFM3's conv/sliding layers do not.[/]"
    )

    if show_metadata:
        table = Table(title="Metadata", header_style="bold", show_lines=False)
        table.add_column("key", style="cyan")
        table.add_column("value")
        for key, value in gguf.metadata.items():
            if key in {"tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.token_type"}:
                continue
            text = _preview(value)
            table.add_row(key, text)
        console.print(table)

    if show_tensors or tensor_filter:
        table = Table(title="Tensors", header_style="bold", show_lines=False)
        table.add_column("name", style="cyan")
        table.add_column("shape")
        table.add_column("type")
        table.add_column("size", justify="right")
        count = 0
        for tensor in gguf.tensors:
            if tensor_filter and tensor_filter not in tensor.name:
                continue
            table.add_row(
                tensor.name,
                " × ".join(str(dim) for dim in tensor.shape),
                tensor.type_name,
                format_bytes(tensor.n_bytes),
            )
            count += 1
        console.print(table)
        console.print(f"[dim]{count} tensors shown[/]")

    return summary


def _kv_head_summary(value: Any) -> str:
    if isinstance(value, list):
        nonzero = sorted({int(item) for item in value if item})
        if not nonzero:
            return "0"
        return str(nonzero[0]) if len(nonzero) == 1 else "/".join(str(item) for item in nonzero)
    return str(value or 0)


def _preview(value: Any) -> str:
    if isinstance(value, list):
        if len(value) <= 8:
            return repr(value)
        return f"[{len(value)} items]"
    text = str(value)
    return text if len(text) <= 120 else text[:117] + "..."


def dump_json(gguf: GGUFFile, ctx: int) -> str:
    return json.dumps(build_summary(gguf, ctx), indent=2, default=str)


def inspect_path(
    path: str | Path,
    *,
    ctx: int | None = None,
    show_metadata: bool = False,
    show_tensors: bool = False,
    tensor_filter: str | None = None,
    as_json: bool = False,
) -> dict[str, Any]:
    gguf = read_gguf(path)
    effective_ctx = ctx or min(int(gguf.arch("context_length", 8192) or 8192), 8192)
    if as_json:
        print(dump_json(gguf, effective_ctx))
        return build_summary(gguf, effective_ctx)
    return print_summary(
        gguf,
        effective_ctx,
        show_metadata=show_metadata,
        show_tensors=show_tensors,
        tensor_filter=tensor_filter,
    )
