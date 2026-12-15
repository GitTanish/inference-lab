"""Lab 03 - KV cache: memory math and paged allocation.

This lab connects three views of the KV cache:

1. the formula from attention math,
2. LFM3's real metadata from the GGUF,
3. a paged allocator simulation.

Run:
    .venv\\Scripts\\python labs\\03_kv_cache.py
    .venv\\Scripts\\python labs\\03_kv_cache.py --ctx 32768

Try changing BLOCK_SIZE or the request mix in `demo_requests()`.
"""

from __future__ import annotations

import argparse

from inference_lab.config import MODEL_REGISTRY, MODELS_DIR, resolve_model
from inference_lab.gguf import format_bytes, read_gguf
from inference_lab.kv_cache import (
    demo_requests,
    memory_comparison,
    simulate,
    summarize_demo,
)


def model_math(ctx: int) -> None:
    path = MODELS_DIR / MODEL_REGISTRY["lfm3-1.7b-q4"].filename
    if not path.exists():
        print(f"[skip] {path.name} is not downloaded; run `ilab setup` for real numbers.")
        return

    gguf = read_gguf(path)
    kv = gguf.kv_cache_bytes(ctx=ctx, kv_dtype="f16")
    raw_heads = gguf.arch("attention.head_count_kv", 0)
    if isinstance(raw_heads, list):
        nonzero = sorted({int(value) for value in raw_heads if value})
        kv_heads = nonzero[0] if nonzero else 0
    else:
        kv_heads = int(raw_heads or 0)
    per_layer_bytes = 2 * kv_heads * kv["head_dim"] * 2  # K and V, f16
    print(f"\nLFM3 KV cache at {ctx:,} tokens (f16)")
    print(f"  attention layers:   {kv['attention_layers']} "
          f"({kv['global_layers']} global + {kv['sliding_layers']} sliding)")
    print(f"  KV heads x head_dim: {kv_heads} x {kv['head_dim']}")
    print(f"  bytes/token/attn layer: {per_layer_bytes:.0f} B")
    print(f"  naive full-context: {format_bytes(kv['full_ctx_bytes'])}")
    print(f"  with sliding window: {format_bytes(kv['effective_ctx_bytes'])}")
    print(
        "  formula: 2 (K,V) * n_kv_heads * head_dim * bytes * token-slots\n"
        "  The 5 sliding layers only keep 256 tokens each; the 13 conv layers "
        "keep no KV at all."
    )


def paged_demo(ctx: int, block_size: int) -> None:
    requests = demo_requests()
    capacity = 40
    snapshots, sequences, cache = simulate(
        requests,
        capacity_blocks=capacity,
        block_size=block_size,
    )

    print(f"\nPaged cache simulation (block_size={block_size}, capacity={capacity} blocks)")
    print(f"{'step':>4} {'active':<12} {'waiting':<12} {'blocks':>8} {'live':>6} {'slot%':>6} events")
    print("-" * 90)
    for snapshot in snapshots:
        if snapshot.step % 4 == 0 or snapshot.admitted or snapshot.completed:
            events = []
            if snapshot.admitted:
                events.append("admit " + ",".join(snapshot.admitted))
            if snapshot.completed:
                events.append("done " + ",".join(snapshot.completed))
            print(
                f"{snapshot.step:>4} {','.join(snapshot.active):<12} "
                f"{','.join(snapshot.waiting):<12} "
                f"{snapshot.used_blocks:>3}/{snapshot.capacity_blocks:<3} "
                f"{snapshot.live_tokens:>6} {snapshot.utilization * 100:>5.0f}% "
                f"{' '.join(events)}"
            )

    print("\n" + summarize_demo(snapshots, sequences))
    print(f"blocks still allocated after the run: {cache.used_blocks}")

    if (MODELS_DIR / MODEL_REGISTRY["lfm3-1.7b-q4"].filename).exists():
        gguf = read_gguf(resolve_model("lfm3-1.7b-q4"))
        per_token = gguf.kv_cache_bytes(ctx=ctx, kv_dtype="f16")["bytes_per_token_all_layers"]
    else:
        per_token = 12_608.0  # LFM3's effective average at 8K context

    comparison = memory_comparison(
        kv_bytes_per_token=per_token,
        context=ctx,
        concurrent_sequences=4,
        paged_tokens_per_sequence=512,
        block_size=block_size,
    )
    print("\nNaive reservation vs. paged allocation (4 sequences, 512 tokens each)")
    print(f"  naive: {format_bytes(comparison['naive_bytes'])}")
    print(f"  paged: {format_bytes(comparison['paged_bytes'])}")
    print(f"  saving factor: {comparison['saving_factor']:.1f}x")
    print(
        "\nWhy it matters: the naive engine reserves max_context per request; "
        "most requests use much less. Paging allocates on demand."
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ctx", type=int, default=8192)
    parser.add_argument("--block-size", type=int, default=16)
    args = parser.parse_args()

    model_math(args.ctx)
    paged_demo(args.ctx, args.block_size)
    print(
        "\nExercise: change --block-size to 4, 8, 32. How does internal "
        "fragmentation change? Then edit the request arrivals in "
        "inference_lab/kv_cache.py."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
