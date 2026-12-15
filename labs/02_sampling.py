"""Lab 02 - Sampling from scratch.

No model required. We start with a toy vector of logits and apply the same
transformations a real sampler uses, so you can see exactly what each knob does.

Run:
    .venv\\Scripts\\python labs\\02_sampling.py

Then edit:
    * LOGITS or TOKEN_NAMES,
    * the configurations in CONFIGS,
    * the seed,
and rerun.
"""

from __future__ import annotations

import numpy as np

from inference_lab.sampling import (
    SamplerConfig,
    distribution,
    entropy,
    sample_token,
    softmax,
    top_tokens,
)

TOKEN_NAMES = [
    "the",
    "a",
    "cat",
    "dog",
    "runs",
    "sleeps",
    "quickly",
    "slowly",
    ".",
    "!",
    "and",
    "very",
]

# A fixed, arbitrary logit vector. Change these numbers and watch the table.
LOGITS = np.array(
    [2.1, 1.8, 0.9, 0.7, 0.2, -0.3, -0.8, -1.1, 1.2, 0.4, 0.1, -1.5],
    dtype=np.float64,
)

CONFIGS = [
    ("greedy", SamplerConfig(temperature=0.0, top_k=0, top_p=1.0, min_p=0.0, seed=7)),
    ("T=0.5", SamplerConfig(temperature=0.5, top_k=0, top_p=1.0, min_p=0.0, seed=7)),
    ("T=1.0", SamplerConfig(temperature=1.0, top_k=0, top_p=1.0, min_p=0.0, seed=7)),
    ("T=1.5", SamplerConfig(temperature=1.5, top_k=0, top_p=1.0, min_p=0.0, seed=7)),
    ("top-k=3", SamplerConfig(temperature=1.0, top_k=3, top_p=1.0, min_p=0.0, seed=7)),
    ("top-p=0.8", SamplerConfig(temperature=1.0, top_k=0, top_p=0.8, min_p=0.0, seed=7)),
    ("min-p=0.2", SamplerConfig(temperature=1.0, top_k=0, top_p=1.0, min_p=0.2, seed=7)),
    (
        "all filters",
        SamplerConfig(
            temperature=0.8, top_k=8, top_p=0.9, min_p=0.05, repeat_penalty=1.0, seed=7
        ),
    ),
]


def main() -> None:
    base = softmax(LOGITS)
    print("Raw softmax (T=1, no filters)")
    print(f"  entropy: {entropy(base):.2f} bits")
    for token_id, probability in top_tokens(base, 12):
        bar = "#" * max(1, int(probability * 50))
        print(f"  {TOKEN_NAMES[token_id]:>8}  {probability:6.3f}  {bar}")

    print("\nPipeline comparisons")
    print(f"{'config':<14} {'kept':>4} {'entropy':>8} {'sampled':>10}  top candidates")
    print("-" * 100)
    for label, config in CONFIGS:
        probs = distribution(LOGITS, config)
        kept = int(np.count_nonzero(probs > 0))
        chosen = sample_token(LOGITS, config)
        candidates = ", ".join(
            f"{TOKEN_NAMES[index]}:{probs[index]:.2f}"
            for index, _ in top_tokens(probs, 4)
            if probs[index] > 0
        )
        print(
            f"{label:<14} {kept:>4} {entropy(probs):>8.2f} "
            f"{TOKEN_NAMES[chosen]:>10}  {candidates}"
        )

    print(
        "\nObservation prompts:\n"
        "  * Why does temperature 0 keep exactly one token?\n"
        "  * Which filter changes entropy most?\n"
        "  * Does top-k=3 keep the same tokens as top-p=0.8?\n"
        "  * What happens if you set min_p=0.9?\n"
        "\nNow edit LOGITS and CONFIGS, or open inference_lab/sampling.py."
    )


if __name__ == "__main__":
    main()
