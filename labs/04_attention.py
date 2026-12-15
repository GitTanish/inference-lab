"""Lab 04 - Attention and the KV cache, from scratch in NumPy.

This lab builds the core of a transformer forward pass:

    attention(Q, K, V) = softmax(Q K^T / sqrt(d)) V

It then shows why the KV cache is legitimate: incremental attention using
cached K/V must match full attention on the same prefix.

Run:
    .venv\\Scripts\\python labs\\04_attention.py

Exercises:
    * remove the causal mask and see what changes,
    * change N_HEADS and N_KV_HEADS,
    * add a second attention layer,
    * replace the toy values with embeddings from a real model.
"""

from __future__ import annotations

import numpy as np

N_TOKENS = 8
HEAD_DIM = 16
N_HEADS = 8
N_KV_HEADS = 2
SEED = 7


def softmax_rows(scores: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over the last axis."""
    shifted = scores - scores.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


def attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    causal: bool = True,
) -> np.ndarray:
    """Scaled dot-product attention for one head.

    q: (n, d), k: (n, d), v: (n, d) -> (n, d)
    """
    d = q.shape[-1]
    scores = q @ k.T / np.sqrt(d)
    if causal:
        mask = np.triu(np.ones((q.shape[0], k.shape[0]), dtype=bool), k=1)
        scores = np.where(mask, -np.inf, scores)
    weights = softmax_rows(scores)
    return weights @ v


def naive_last_token(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Attention output for the last query position, using all K/V."""
    return attention(q, k, v, causal=True)[-1]


def cached_last_token(
    q_new: np.ndarray,
    cache_k: np.ndarray,
    cache_v: np.ndarray,
) -> np.ndarray:
    """Compute attention for one new query against already-cached K/V.

    The caller appends the new K/V to the cache. No causal mask is needed:
    the cache contains only positions <= the current one.
    """
    scores = q_new @ cache_k.T / np.sqrt(q_new.shape[-1])
    weights = softmax_rows(scores)
    return weights @ cache_v


def run_kv_cache_demo() -> None:
    rng = np.random.default_rng(SEED)
    q = rng.normal(size=(N_TOKENS, HEAD_DIM))
    k = rng.normal(size=(N_TOKENS, HEAD_DIM))
    v = rng.normal(size=(N_TOKENS, HEAD_DIM))

    full = attention(q, k, v, causal=True)
    print(f"full attention output shape: {full.shape}")
    print(f"first row (only token 0 visible): {full[0, :4]} ...")

    cache_k = np.empty((0, HEAD_DIM))
    cache_v = np.empty((0, HEAD_DIM))
    incremental = []
    for position in range(N_TOKENS):
        cache_k = np.vstack([cache_k, k[position : position + 1]])
        cache_v = np.vstack([cache_v, v[position : position + 1]])
        output = cached_last_token(q[position], cache_k, cache_v)
        incremental.append(output)

    incremental = np.stack(incremental)
    max_error = float(np.abs(incremental - full).max())
    print(f"incremental shape: {incremental.shape}")
    print(f"max |cached - full|: {max_error:.2e}")
    print(f"KV entries after {N_TOKENS} tokens: {cache_k.shape[0]}")
    assert max_error < 1e-12, "KV-cached attention must match full attention"

    # Memory: every cached token stores one K and one V per KV head.
    bytes_per_token = 2 * N_KV_HEADS * HEAD_DIM * 2  # f16
    print(
        f"\nWith GQA ({N_HEADS} query heads, {N_KV_HEADS} KV heads), "
        f"each token costs {bytes_per_token} bytes of f16 KV per layer."
    )
    print(
        f"At 8,192 tokens and 11 attention layers: "
        f"{bytes_per_token * 8192 * 11 / 1024**2:.1f} MiB (before sliding-window savings)."
    )


def run_gqa_demo() -> None:
    rng = np.random.default_rng(SEED + 1)
    q = rng.normal(size=(N_TOKENS, N_HEADS, HEAD_DIM))
    k = rng.normal(size=(N_TOKENS, N_KV_HEADS, HEAD_DIM))
    v = rng.normal(size=(N_TOKENS, N_KV_HEADS, HEAD_DIM))

    groups = N_HEADS // N_KV_HEADS
    # Each KV head is shared by `groups` consecutive query heads.
    k_expanded = np.repeat(k, groups, axis=1)
    v_expanded = np.repeat(v, groups, axis=1)

    outputs = np.zeros((N_TOKENS, N_HEADS, HEAD_DIM))
    for head in range(N_HEADS):
        outputs[:, head, :] = attention(
            q[:, head, :], k_expanded[:, head, :], v_expanded[:, head, :], causal=True
        )

    print(f"\nGQA shapes: q={q.shape}, k={k.shape}, v={v.shape}")
    print(f"expanded K/V: {k_expanded.shape}, {v_expanded.shape}")
    print(f"output: {outputs.shape}")
    print(
        "The cache stores only the 2 KV heads; expansion happens on the fly "
        "during attention. That is the memory saving."
    )


def main() -> None:
    print("=== 1. Full causal attention ===")
    run_kv_cache_demo()
    print("\n=== 2. Grouped-query attention (GQA) ===")
    run_gqa_demo()
    print(
        "\nNow try:\n"
        "  * change N_TOKENS to 32 and see the causal pattern,\n"
        "  * set causal=False and compare,\n"
        "  * change N_KV_HEADS to 8 (multi-head) and recompute the cache size,\n"
        "  * extend `cached_last_token` to append K/V inside the helper.\n"
    )


if __name__ == "__main__":
    main()
