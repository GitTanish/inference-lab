"""Lab 05 - Quantization and GGUF memory math.

Reads the real GGUF and shows how bits per weight become file size. Then it
compares hypothetical precisions and any other downloaded models.

Run:
    .venv\\Scripts\\python labs\\05_quantization.py
    .venv\\Scripts\\python labs\\05_quantization.py --model lfm3-1.7b-qad

No server is needed. This lab only parses the file header and tensor directory.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from inference_lab.config import MODEL_REGISTRY, MODELS_DIR, resolve_model
from inference_lab.gguf import format_bytes, format_count, read_gguf


def show_model(label: str, path: Path) -> None:
    gguf = read_gguf(path)
    print(f"\n=== {label} ===")
    print(f"file:            {path.name}")
    print(f"parameters:      {format_count(gguf.parameter_count)}")
    print(f"tensors:         {gguf.tensor_count}")
    print(f"on-disk size:    {format_bytes(gguf.file_size)}")
    print(f"tensor bytes:    {format_bytes(gguf.tensor_bytes)}")
    print(f"bits/weight:     {gguf.bits_per_weight:.3f}")
    print(f"overhead:        {format_bytes(gguf.file_size - gguf.tensor_bytes)}")

    print("\nquant mix:")
    print(f"{'type':<10} {'tensors':>7} {'parameters':>12} {'size':>12} {'bits/w':>8}")
    for type_name, tensors, parameters, size in gguf.type_breakdown():
        print(
            f"{type_name:<10} {tensors:>7} {format_count(parameters):>12} "
            f"{format_bytes(size):>12} {size * 8 / parameters:>8.2f}"
        )

    # Hypothetical sizes for the same parameter count.
    print("\nhypothetical size at other bit widths:")
    for bits in (2.5, 3.5, 4.0, 4.5, 5.05, 6.56, 8.5, 16.0):
        size = gguf.parameter_count * bits / 8
        marker = "  <- this file" if abs(bits - gguf.bits_per_weight) < 0.2 else ""
        print(f"  {bits:>5.2f} bits/weight: {format_bytes(size):>10}{marker}")


def block_examples() -> None:
    print("\n=== block layout examples ===")
    examples = [
        ("Q4_0", 32, 18, "one f16 scale + 32 x 4-bit values"),
        ("Q4_K", 256, 144, "super-block with scales and min values"),
        ("Q6_K", 256, 210, "6-bit values with higher-precision scales"),
        ("Q8_0", 32, 34, "one f16 scale + 32 x 8-bit values"),
    ]
    for name, block_size, bytes_per_block, note in examples:
        bits = bytes_per_block * 8 / block_size
        print(
            f"  {name:<5} {block_size:>3} weights / {bytes_per_block:>3} bytes "
            f"= {bits:.2f} bits/weight  ({note})"
        )
    print(
        "\nThe extra bits are scales/metadata. That is why Q4_K_M is 5.05 "
        "bits/weight, not 4.0."
    )


def compare_installed() -> None:
    print("\n=== installed models ===")
    found = False
    for spec in MODEL_REGISTRY.values():
        path = MODELS_DIR / spec.filename
        if not path.exists():
            continue
        found = True
        try:
            gguf = read_gguf(path)
            print(
                f"  {spec.key:<18} {format_bytes(gguf.file_size):>10}  "
                f"{gguf.bits_per_weight:5.2f} bits/w  {spec.label}"
            )
        except Exception as exc:
            print(f"  {spec.key:<18} error: {exc}")
    if not found:
        print("  none found; run `ilab download <key>`")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="lfm3-1.7b-q4")
    args = parser.parse_args()

    try:
        path = resolve_model(args.model)
    except FileNotFoundError as exc:
        print(exc)
        return 1

    show_model(args.model, path)
    block_examples()
    compare_installed()
    print(
        "\nExercise: compute the expected size of Q8_0 and compare with "
        "`ilab download lfm3-1.7b-q8`. Which tensors would you keep at higher "
        "precision if you designed a mixed quant?"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
