"""Sampling from scratch.

A language model outputs one logit per vocabulary token. Turning those logits
into the next token involves a small pipeline:

    logits -> repetition penalty -> temperature -> top-k -> top-p -> min-p -> sample

llama.cpp uses a slightly different order internally, but the concepts are the
same. Implementations here are intentionally small and readable.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np


@dataclass
class SamplerConfig:
    temperature: float = 0.8
    top_k: int = 40
    top_p: float = 0.95
    min_p: float = 0.0
    repeat_penalty: float = 1.0
    repeat_last_n: int = 64
    seed: int | None = None


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable softmax.

    temperature -> 0 approaches greedy; temperature > 1 flattens the distribution.
    """
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim != 1:
        raise ValueError("softmax expects a 1-D array of logits")
    if temperature <= 0:
        result = np.zeros_like(logits)
        result[int(np.argmax(logits))] = 1.0
        return result

    scaled = logits / temperature
    scaled = scaled - np.max(scaled)
    exp = np.exp(scaled)
    total = exp.sum()
    return exp / total


def apply_repetition_penalty(
    logits: np.ndarray,
    token_ids: Iterable[int],
    penalty: float,
    *,
    last_n: int = 64,
) -> np.ndarray:
    """Penalise tokens that already appeared in the recent context.

    Follows llama.cpp's convention: positive logits are divided, negative
    logits are multiplied, so the penalty always pushes a token down.
    """
    if penalty == 1.0:
        return logits
    result = np.array(logits, dtype=np.float64, copy=True)
    recent = list(token_ids)[-last_n:]
    for token_id in recent:
        if 0 <= token_id < result.size:
            if result[token_id] > 0:
                result[token_id] /= penalty
            else:
                result[token_id] *= penalty
    return result


def top_k_filter(probs: np.ndarray, k: int) -> np.ndarray:
    """Keep the k most likely tokens, renormalise."""
    if k <= 0 or k >= probs.size:
        return probs
    result = np.zeros_like(probs)
    keep = np.argpartition(probs, -k)[-k:]
    result[keep] = probs[keep]
    total = result.sum()
    return result / total if total > 0 else probs


def top_p_filter(probs: np.ndarray, p: float) -> np.ndarray:
    """Nucleus sampling: keep the smallest set whose mass reaches p."""
    if p >= 1.0 or p <= 0.0:
        return probs
    order = np.argsort(probs)[::-1]
    sorted_probs = probs[order]
    cumulative = np.cumsum(sorted_probs)
    # Keep tokens up to and including the one that crosses p.
    cutoff = int(np.searchsorted(cumulative, p, side="left"))
    keep_count = min(cutoff + 1, probs.size)
    keep = order[:keep_count]
    result = np.zeros_like(probs)
    result[keep] = probs[keep]
    total = result.sum()
    return result / total if total > 0 else probs


def min_p_filter(probs: np.ndarray, min_p: float) -> np.ndarray:
    """Drop tokens below min_p * (probability of the most likely token)."""
    if min_p <= 0:
        return probs
    threshold = float(probs.max()) * min_p
    result = np.where(probs >= threshold, probs, 0.0)
    total = result.sum()
    return result / total if total > 0 else probs


def entropy(probs: np.ndarray) -> float:
    """Shannon entropy in bits. Higher = more uncertainty."""
    nonzero = probs[probs > 0]
    return float(max(0.0, -(nonzero * np.log2(nonzero)).sum()))


def top_tokens(probs: np.ndarray, k: int = 10) -> list[tuple[int, float]]:
    order = np.argsort(probs)[::-1][:k]
    return [(int(index), float(probs[index])) for index in order]


def distribution(
    logits: np.ndarray,
    config: SamplerConfig,
    *,
    recent_tokens: Iterable[int] = (),
) -> np.ndarray:
    """Run the whole sampling pipeline and return final probabilities."""
    adjusted = apply_repetition_penalty(
        logits,
        recent_tokens,
        config.repeat_penalty,
        last_n=config.repeat_last_n,
    )
    probs = softmax(adjusted, config.temperature)
    probs = top_k_filter(probs, config.top_k)
    probs = top_p_filter(probs, config.top_p)
    probs = min_p_filter(probs, config.min_p)
    return probs


def sample_token(
    logits: np.ndarray,
    config: SamplerConfig,
    *,
    recent_tokens: Iterable[int] = (),
) -> int:
    """Return a sampled token id."""
    if config.temperature <= 0:
        return int(np.argmax(logits))
    probs = distribution(logits, config, recent_tokens=recent_tokens)
    rng = np.random.default_rng(config.seed)
    return int(rng.choice(probs.size, p=probs))


def synthetic_logits(vocab_size: int = 12, seed: int = 7) -> np.ndarray:
    """A deterministic toy distribution for experiments."""
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, 2.0, size=vocab_size)


def format_distribution(
    probs: np.ndarray,
    token_names: list[str] | None = None,
    k: int = 10,
) -> list[tuple[str, float, float]]:
    """Return (name, probability, bits) rows for display."""
    rows = []
    for token_id, probability in top_tokens(probs, k):
        name = (
            token_names[token_id]
            if token_names and token_id < len(token_names)
            else f"token[{token_id}]"
        )
        rows.append((name, probability, -np.log2(probability) if probability > 0 else float("inf")))
    return rows
