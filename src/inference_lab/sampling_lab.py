"""Sampling experiments: sweeps and next-token distribution inspection."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .client import LlamaClient
from .config import BENCH_DIR
from .sampling import (
    SamplerConfig,
    distribution,
    entropy,
    sample_token,
    synthetic_logits,
    top_tokens,
)

console = Console()


@dataclass
class Variant:
    name: str
    temperature: float
    top_k: int
    top_p: float
    min_p: float
    repeat_penalty: float
    max_tokens: int = 64


VARIANTS = [
    Variant("greedy", 0.0, 0, 1.0, 0.0, 1.0),
    Variant("LFM3 general", 0.1, 50, 0.95, 0.05, 1.1),
    Variant("balanced", 0.7, 50, 0.95, 0.05, 1.1),
    Variant("creative", 1.2, 80, 0.98, 0.02, 1.1),
    Variant("top-p only", 0.8, 0, 0.90, 0.0, 1.1),
    Variant("min-p only", 0.8, 0, 1.0, 0.10, 1.1),
    Variant("greedy + repetition", 0.0, 0, 1.0, 0.0, 1.3),
]


def run_sweep(
    client: LlamaClient,
    prompt: str,
    *,
    max_tokens: int = 64,
    seed: int = 1234,
    save: bool = True,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for variant in VARIANTS:
        config = variant
        result = client.chat(
            [{"role": "user", "content": prompt}],
            max_tokens=min(max_tokens, config.max_tokens) if max_tokens else config.max_tokens,
            temperature=config.temperature,
            top_k=config.top_k,
            top_p=config.top_p,
            min_p=config.min_p,
            repeat_penalty=config.repeat_penalty,
            seed=seed,
            chat_template_kwargs={"enable_thinking": False},
        )
        stats = result.stats
        results.append(
            {
                "variant": config.name,
                "temperature": config.temperature,
                "top_k": config.top_k,
                "top_p": config.top_p,
                "min_p": config.min_p,
                "repeat_penalty": config.repeat_penalty,
                "text": result.text,
                "decode_tps": stats.decode_tps if stats else None,
                "completion_tokens": stats.completion_tokens if stats else 0,
                "ttft_ms": stats.ttft_ms if stats else None,
            }
        )

    table = Table(title=f"Sampling sweep · {prompt[:60]!r}", header_style="bold")
    table.add_column("variant")
    table.add_column("temp", justify="right")
    table.add_column("top-k", justify="right")
    table.add_column("top-p", justify="right")
    table.add_column("min-p", justify="right")
    table.add_column("rep", justify="right")
    table.add_column("tok/s", justify="right", style="green")
    table.add_column("reply (first 120 chars)", max_width=60)
    for row in results:
        text = " ".join(row["text"].split())
        if len(text) > 120:
            text = text[:117] + "..."
        table.add_row(
            row["variant"],
            f"{row['temperature']:.1f}",
            str(row["top_k"]),
            f"{row['top_p']:.2f}",
            f"{row['min_p']:.2f}",
            f"{row['repeat_penalty']:.1f}",
            f"{row['decode_tps']:.1f}" if row["decode_tps"] else "-",
            text,
        )
    console.print(table)
    console.print(
        Panel(
            "[bold]What to notice[/]\n"
            "• Temperature 0 is greedy: same prompt and seed produce the same output.\n"
            "• Higher temperature flattens the distribution; top-k/top-p/min-p cut the tail.\n"
            "• Repetition penalty changes the distribution based on recent tokens.\n"
            "• LFM3's model card recommends temp 0.1, top-k 50, repeat penalty 1.1 for general chat.\n"
            "[dim]For math/STEM the card recommends temp 1.0, top-p 0.95, top-k 20.[/]",
            border_style="yellow",
        )
    )

    if save:
        path = BENCH_DIR / f"sampling-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
        path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        console.print(f"[dim]saved {path}[/]")
    return results


def run_inspect(
    client: LlamaClient,
    prompt: str,
    *,
    top_n: int = 20,
    seed: int = 42,
) -> dict[str, Any]:
    """Ask the model for the next-token distribution, then filter it ourselves."""
    result = client.completion(
        prompt,
        n_predict=1,
        temperature=1.0,
        top_k=0,
        top_p=1.0,
        min_p=0.0,
        repeat_penalty=1.0,
        n_probs=top_n,
        seed=seed,
        cache_prompt=False,
    )
    if not result.probabilities:
        raise RuntimeError("The server returned no probabilities; is n_probs supported?")

    first = result.probabilities[0]
    alternatives: list[dict[str, Any]] = first.get("top_logprobs") or []
    alternatives = sorted(alternatives, key=lambda item: item["logprob"], reverse=True)
    logits = np.array([item["logprob"] for item in alternatives], dtype=np.float64)
    probs = np.exp(logits)
    probs = probs / probs.sum()
    tokens = [item.get("token", "?") for item in alternatives]
    prompt_tokens = client.tokenize(prompt, add_special=False)
    total_mass = float(np.exp(logits).sum())

    table = Table(
        title=f"Next token after {prompt[-60:]!r} · top {len(alternatives)}",
        header_style="bold",
    )
    table.add_column("#", justify="right", style="dim")
    table.add_column("token", style="cyan")
    table.add_column("logprob", justify="right")
    table.add_column("probability", justify="right")
    table.add_column("bar")
    for index, (token, probability) in enumerate(zip(tokens, probs, strict=False), start=1):
        bar = "█" * max(1, int(probability * 40))
        table.add_row(str(index), repr(token), f"{logits[index - 1]:.3f}", f"{probability:.4f}", bar)
    console.print(table)
    console.print(
        f"[dim]top-{len(alternatives)} mass = {total_mass:.4f}; entropy = {entropy(probs):.2f} bits. "
        "Only the returned candidates are shown.[/]"
    )

    filter_table = Table(title="What each sampler keeps", header_style="bold")
    filter_table.add_column("config")
    filter_table.add_column("kept", justify="right")
    filter_table.add_column("entropy", justify="right")
    filter_table.add_column("sampled", style="green")
    filter_table.add_column("top candidates")

    configs = [
        SamplerConfig(temperature=1.0, top_k=0, top_p=1.0, min_p=0.0, repeat_penalty=1.0),
        SamplerConfig(temperature=0.1, top_k=50, top_p=0.95, min_p=0.05, repeat_penalty=1.1),
        SamplerConfig(temperature=0.8, top_k=0, top_p=0.90, min_p=0.0, repeat_penalty=1.0),
        SamplerConfig(temperature=0.8, top_k=0, top_p=1.0, min_p=0.10, repeat_penalty=1.0),
        SamplerConfig(temperature=1.2, top_k=80, top_p=0.98, min_p=0.02, repeat_penalty=1.0),
    ]
    for config in configs:
        filtered = distribution(logits, config, recent_tokens=prompt_tokens)
        kept = int(np.count_nonzero(filtered > 0))
        chosen = sample_token(logits, config, recent_tokens=prompt_tokens)
        chosen_token = tokens[chosen] if chosen < len(tokens) else "?"
        candidates = ", ".join(
            f"{tokens[index]!r}:{filtered[index]:.2f}"
            for index, _ in top_tokens(filtered, 4)
            if filtered[index] > 0
        )
        filter_table.add_row(
            f"T={config.temperature} k={config.top_k} p={config.top_p} min={config.min_p}",
            str(kept),
            f"{entropy(filtered):.2f}",
            repr(chosen_token),
            candidates,
        )
    console.print(filter_table)
    console.print(
        Panel(
            "[bold]What to notice[/]\n"
            "• logits → softmax → probabilities. Temperature rescales logits before softmax.\n"
            "• Top-k keeps a fixed count; top-p keeps a probability mass; min-p keeps a relative threshold.\n"
            "• Lower temperature makes the top token dominate; entropy falls.\n"
            "• The server sampled one token, but this view shows the distribution it sampled from.\n"
            "[dim]The probabilities are renormalised over the returned top-N candidates only.[/]",
            border_style="yellow",
        )
    )
    return {
        "prompt": prompt,
        "alternatives": alternatives,
        "top_n_mass": total_mass,
        "entropy_bits": entropy(probs),
    }


def run_synthetic() -> None:
    names = ["the", "a", "cat", "dog", "runs", "sleeps", "quickly", "slowly", ".", "!", "and", "very"]
    logits = synthetic_logits(len(names), seed=7)
    configs = [
        ("greedy", SamplerConfig(temperature=0.0, top_k=0, top_p=1.0, min_p=0.0, repeat_penalty=1.0, seed=42)),
        ("T=0.5", SamplerConfig(temperature=0.5, top_k=0, top_p=1.0, min_p=0.0, repeat_penalty=1.0, seed=42)),
        ("T=1.0", SamplerConfig(temperature=1.0, top_k=0, top_p=1.0, min_p=0.0, repeat_penalty=1.0, seed=42)),
        ("top-k=3", SamplerConfig(temperature=1.0, top_k=3, top_p=1.0, min_p=0.0, repeat_penalty=1.0, seed=42)),
        ("top-p=0.8", SamplerConfig(temperature=1.0, top_k=0, top_p=0.8, min_p=0.0, repeat_penalty=1.0, seed=42)),
        ("min-p=0.2", SamplerConfig(temperature=1.0, top_k=0, top_p=1.0, min_p=0.2, repeat_penalty=1.0, seed=42)),
        ("all filters", SamplerConfig(temperature=0.8, top_k=40, top_p=0.9, min_p=0.05, repeat_penalty=1.0, seed=42)),
    ]

    table = Table(title="Synthetic logits → sampling", header_style="bold")
    table.add_column("config")
    table.add_column("kept", justify="right")
    table.add_column("entropy", justify="right")
    table.add_column("top 5 (name:prob)")
    table.add_column("sampled", style="green")
    for label, config in configs:
        probs = distribution(logits, config)
        kept = int(np.count_nonzero(probs > 0))
        candidates = ", ".join(
            f"{names[index]}:{probs[index]:.2f}" for index, _ in top_tokens(probs, 5) if probs[index] > 0
        )
        chosen = sample_token(logits, config)
        table.add_row(f"{label} ({config.temperature})", str(kept), f"{entropy(probs):.2f}", candidates, names[chosen])
    console.print(table)
    console.print(
        Panel(
            "[bold]Try it in code[/]\n"
            "Open `src/inference_lab/sampling.py`. Every function is small:\n"
            "`softmax`, `top_k_filter`, `top_p_filter`, `min_p_filter`, `sample_token`.\n"
            "Change the synthetic logits or the seed and watch the distribution move.",
            border_style="yellow",
        )
    )
