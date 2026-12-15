# 05 - Quantization: fitting a model into memory

A 1.7B parameter model at 16-bit precision needs about 3.4 GB just for weights.
The Q4_K_M file is about 1.02 GiB. Quantization is how that happens, and it is
one of the most practical topics in local inference.

---

## Precision, bits, and bytes

Floating-point formats:

| Format | Bits | Bytes/weight | Notes |
|---|---:|---:|---|
| FP32 | 32 | 4 | Training default; too large for local inference |
| FP16 | 16 | 2 | Common inference baseline |
| BF16 | 16 | 2 | Wider exponent range; common for training |
| Q8_0 | ~8.5 | ~1.06 | Near-lossless, larger |
| Q6_K | ~6.6 | ~0.82 | High quality |
| Q5_K_M | ~5.7 | ~0.71 | Good balance |
| Q4_K_M | ~5.05 | ~0.63 | Default for this lab |
| Q3_K_M | ~3.9 | ~0.49 | Noticeable quality loss |
| Q2_K | ~2.6 | ~0.33 | Experimental; often degraded |

The "bits per weight" includes scale factors and other metadata, so it is higher
than the nominal bit width. `ilab inspect` computes it from the actual tensor
bytes.

For 1.73B parameters:

```
size ≈ parameters * bits_per_weight / 8
```

At 5.05 bits/weight:

```
1.73e9 * 5.05 / 8 ≈ 1.09 GB
```

That matches the 1.02 GiB file.

---

## Block quantization

You cannot quantize each weight independently to 4 bits and expect good
results; the dynamic range is too wide. Instead, quantizers work in **blocks**:

```
[ 32 or 256 weights ] -> one scale (and sometimes a min/zero point)
                      -> packed low-bit values
```

For Q4_0, a block of 32 weights stores one f16 scale and 32 4-bit values:

```
32 * 4 bits + 16 bits = 144 bits = 18 bytes
```

That is 4.5 bits/weight, not 4.0. The extra bits are the scale.

K-quants (Q2_K through Q6_K) use 256-weight super-blocks with more sophisticated
scales and mixed precision. Q4_K_M is a **mixed** quant: most tensors use Q4_K,
but some important tensors (often the first/last layers or embeddings) use
Q6_K. That is why its average is 5.05 bits/weight, not 4.5.

The `M` in Q4_K_M stands for "medium". There are also `S` (small) and `L`
(large) variants with different tensor mixes. The naming is llama.cpp-specific.

---

## What LFM3's file actually contains

Run:

```powershell
.venv\Scripts\ilab inspect
```

The quantization table on the reference Q4_K_M file:

| Type | Tensors | Parameters | Size | Bits/weight |
|---|---:|---:|---:|---:|
| Q4_K | 136 | 1.27B | 682.5 MiB | 4.50 |
| Q6_K | 18 | 456.1M | 356.8 MiB | 6.56 |
| F32 | 133 | 388K | 1.5 MiB | 32.0 |

Total: 287 tensors, 1.73B parameters, 1.02 GiB, 5.05 bits/weight.

Notice:

- Q4_K covers most of the weights.
- Q6_K protects a smaller set of sensitive tensors.
- F32 is used for tiny tensors like norms and biases. Their parameter count is
  negligible, but 32 bits each.

You can see the per-tensor types with:

```powershell
.venv\Scripts\ilab inspect --tensors --tensor blk.0
```

---

## Quantization-aware distillation (QAD)

Liquid AI also publishes `LFM3-1.7B-QAD-Q4_0.gguf` (about 1.00 GB). QAD stands
for quantization-aware distillation: the model was trained or adapted with
quantization in the loop, so it can retain more quality at a low bit width.

This lab's registry includes it:

```powershell
.venv\Scripts\ilab download lfm3-1.7b-qad
```

Then compare:

```powershell
.venv\Scripts\ilab chat --model lfm3-1.7b-qad
.venv\Scripts\ilab bench --model lfm3-1.7b-qad --suite decode
```

QAD Q4_0 uses a simpler 4-bit format than Q4_K_M. It may be faster or slower
depending on the CPU kernels, and quality can differ. Measure, do not assume.

---

## Quality vs. speed vs. size

Quantization affects three axes:

1. **Memory** - smaller weights fit in RAM and leave room for the KV cache.
2. **Speed** - lower-bit formats move fewer bytes, which helps
   memory-bandwidth-bound decode. But dequantization costs compute, and some
   formats have faster kernels than others.
3. **Quality** - lower precision loses information. The loss is not uniform:
   small models, code, math, and long contexts are often more sensitive.

On a CPU, decode is often bandwidth-bound, so Q4 can be faster than Q8. But
Q4_K's dequantization is more complex than Q4_0's. The only reliable answer is a
controlled benchmark.

### A fair comparison

Keep everything constant except the model:

```powershell
.venv\Scripts\ilab bench --model lfm3-1.7b-q4  --suite decode --runs 3
.venv\Scripts\ilab bench --model lfm3-1.7b-qad --suite decode --runs 3
.venv\Scripts\ilab bench --model lfm3-1.7b-q8  --suite decode --runs 3
```

Then run the same prompts and compare outputs, not just tok/s. Quality is
subjective, but you can use a small task set:

- factual questions,
- arithmetic,
- code generation,
- summarization,
- instruction following,
- long-context retrieval.

Record both speed and quality. A faster model that is wrong is not faster in
practice.

---

## Quantization is not compression of activations

Weight quantization is offline: the GGUF file stores quantized weights. At
runtime, the engine dequantizes blocks on the fly (or uses fused kernels) to
compute.

The KV cache is separate. It can also be quantized (`--cache-type-k q8_0`), but
that is a runtime choice. Quantizing weights does not automatically quantize the
KV cache.

Embeddings and output layers are often kept at higher precision because they
are sensitive and accessed frequently. That is why the quant mix is not uniform.

---

## How to read a GGUF quant name

```
Q4_K_M
│ │ │ └─ medium tensor mix
│ │ └─── K-quant super-block format
│ └───── 4-bit nominal
└─────── quantized
```

Other common names:

- `Q4_0`: legacy 4-bit, 32-weight blocks, one scale.
- `Q5_K_M`, `Q6_K`: higher quality.
- `Q8_0`: near-lossless, ~8.5 bits/weight.
- `IQ4_XS`, `IQ3_XXS`: important-matrix quantization; more complex, often
  better at very low bit widths.
- `F16`, `BF16`: unquantized baselines.

Not every format is supported by every backend or CPU. llama.cpp chooses
kernels based on the CPU's instruction set.

---

## Exercises

1. Compute the expected file size for 1.73B parameters at 4.5, 5.05, 6.56, and
   8.5 bits/weight. Compare with the registry sizes.
2. Run `ilab inspect --tensors --tensor token_embd`. What type is the embedding
   matrix? Why might it be kept larger?
3. Download the QAD model and compare decode speed and output on three prompts.
4. Quantize the KV cache to q8_0 and measure memory and speed. Does quality
   change on your task?
5. Try Q2_K or Q3_K if available. Find a prompt where the quality loss is
   obvious. Is it arithmetic, code, or prose?
6. Explain why Q4_K_M is 5.05 bits/weight rather than 4.0.

---

## Key takeaway

Quantization stores weights in low-bit blocks with shared scales. It reduces
memory and often speeds up bandwidth-bound decode, at some quality cost. The
right format depends on the model, the CPU, and the task. `ilab inspect` shows
exactly what is in the file; benchmarks and task evaluations show what it costs.

Next: [06 - LFM3 architecture](06-lfm3-architecture.md).
