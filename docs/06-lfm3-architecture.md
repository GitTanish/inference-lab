# 06 - LFM3 architecture: a tri-hybrid model

LFM3 is not a vanilla transformer. It interleaves three kinds of layers:
convolutions, sliding-window attention, and full attention. The result is a
small model that is cheap on CPUs and supports a very long context.

This note explains what is in the GGUF, why it is arranged that way, and what it
means for inference.

---

## The shape of the model

From the model config and `ilab inspect`:

| Property | Value |
|---|---|
| Parameters | 1.73B |
| Layers | 24 |
| Hidden size | 2,048 |
| Feed-forward size | 7,680 |
| Query heads | 16 |
| KV heads | 4 (GQA) |
| Head dimension | 128 |
| Vocabulary | 128,000 |
| Context | 262,144 |
| Layer pattern | 13 conv + 5 sliding + 6 full |
| Sliding window | 256 tokens |
| Conv cache | 7 timesteps |
| Embeddings | tied |
| Norm | RMSNorm, sandwich norm |

The layer pattern is explicit:

```
0 conv    1 conv    2 full    3 conv    4 sliding
5 conv    6 full    7 conv    8 sliding 9 conv
10 full   11 conv   12 sliding 13 conv   14 full
15 conv   16 sliding 17 conv   18 full   19 conv
20 sliding 21 conv  22 full    23 conv
```

Every fourth layer after layer 2 is full attention. The layer before it is
sliding attention. Convolutions fill the gaps.

---

## Why convolutions?

Attention is expensive: it compares every token with every previous token. A
short convolution mixes information only across a small local window, using a
fixed-size kernel and a small recurrent state. It is cheap, parallel-friendly,
and good at local patterns: morphology, punctuation, short-range syntax.

LFM3 uses a **gated short convolution** with a cache of 7 timesteps. The state is
tiny compared with a KV cache. A convolution layer has no keys or values, so it
does not grow with context.

This is the main reason LFM3 can support 256K context without a 10+ GiB KV cache:
13 of its 24 layers keep no KV cache at all.

---

## Why sliding attention?

A sliding-window attention layer lets each token attend only to the last 256
tokens. That is enough for local structure, and the KV cache is capped at 256
entries per sequence. It is much cheaper than full attention at long context.

LFM3 has 5 sliding layers. Each one keeps at most 256 tokens of K/V. At f16,
that is about 0.5 MiB per sequence per layer, or 2.5 MiB total for the five
sliding layers. Compare with full attention at 8K context: 16 MiB per layer.

The sliding layers use a smaller RoPE base (10,000) than the full layers
(1,000,000). The full layers use partial rotary embeddings (50% of dimensions),
which is a common long-context trick.

---

## Why full attention?

Local mixing is not enough for long-range dependencies: coreference, document
structure, retrieving a fact from thousands of tokens earlier, and multi-step
reasoning. LFM3 keeps 6 full-attention layers for that.

Full attention layers keep the entire context in the KV cache. At 8K context,
each full layer costs about 16 MiB at f16. Six layers cost about 96 MiB. At 256K
context, six layers cost about 3.0 GiB. That is the long-context budget.

The mix is a compromise:

- convolutions: cheap local mixing, no KV cache,
- sliding attention: stronger local mixing, small KV cache,
- full attention: global mixing, large KV cache.

The ratio (13:5:6) is the architecture's main design choice.

---

## Grouped-query attention (GQA)

LFM3 has 16 query heads and 4 KV heads. Each KV head is shared by 4 query heads.
This reduces the KV cache by 4x compared with multi-head attention, while
preserving 16 query projections.

GQA is a standard optimization in modern LLMs. It is especially valuable for
long context and batched serving.

The GGUF metadata stores `head_count_kv` as a per-layer array:

```
[0, 0, 4, 0, 4, 0, 4, ...]
```

The zero entries are convolution layers. This is how `ilab inspect` derives the
layer map without hard-coding LFM3's pattern.

---

## Tied embeddings

`tie_word_embeddings: true` means the input embedding matrix and the output
projection share weights. That saves parameters and memory. In the GGUF file,
the tensor may appear once and be reused; `ilab inspect` counts what is stored.

Tied embeddings are common in small models. They couple the input and output
representations, which can help or hurt depending on the task.

---

## Sandwich norm

LFM3 uses a "sandwich" normalization: RMSNorm is applied both before and after
each sublayer (attention or convolution/FFN), rather than only before. This is
a training-stability technique used in several modern architectures.

You do not need to implement it to run the model, but it explains the extra
norm tensors in the GGUF and why the tensor count is higher than a minimal
transformer.

---

## What this means for inference

1. **Prefill** still processes all layers for all prompt tokens, but the
   convolution and sliding layers are cheaper than full attention at long
   context. Prefill cost is not dominated by full attention until the prompt is
   very long.
2. **Decode** is dominated by the full-attention layers at long context. The
   convolution layers are constant-time; the sliding layers are capped.
3. **KV memory** is much lower than a vanilla transformer of the same size.
4. **Kernel support** matters. Hybrid architectures need specialized kernels for
   convolutions and sliding attention. llama.cpp supports LFM3 from build
   b11960+, but other runtimes may lag.

On a CPU, the convolution layers are a good fit: they are regular, cache-friendly
operations with no quadratic attention. The model feels fast for its size.

---

## Inspecting the tensors

```powershell
.venv\Scripts\ilab inspect --metadata
.venv\Scripts\ilab inspect --tensors --tensor blk.2
.venv\Scripts\ilab inspect --tensors --tensor shortconv
```

You will see names like:

- `token_embd.weight`
- `blk.N.attn_q.weight`, `attn_k.weight`, `attn_v.weight`, `attn_output.weight`
- `blk.N.ffn_gate.weight`, `ffn_up.weight`, `ffn_down.weight`
- `blk.N.shortconv.*` on convolution layers
- `blk.N.attn_norm.weight`, `ffn_norm.weight`
- `output_norm.weight`, `output.weight` (possibly tied)

Tensor names are not standardized across architectures. The GGUF metadata and
the model's `config.json` are the source of truth.

---

## Context length caveats

The model supports 262,144 tokens, but that does not mean you should use it on
this machine:

- KV cache at full context is ~3.0 GiB at f16.
- Prefill of a 256K prompt would take hours at ~75 tok/s.
- Attention cost grows with context, so decode slows down.
- Quality at extreme lengths may degrade even if the window supports it.

For this lab, 8K is a good default. Try 16K or 32K only when you have a specific
long-context experiment. Watch memory and TTFT.

---

## Exercises

1. Count the layer types in `ilab inspect`. Confirm 13 conv, 5 sliding, 6 full.
2. Compute the KV cache at 8K and 32K. Which layers dominate? Why?
3. Find a convolution layer's tensors with `--tensor blk.0`. What shapes do you
   see? How do they differ from an attention layer?
4. Compare LFM3's KV estimate with a hypothetical 24-layer full-attention model
   with the same heads. How much memory does the hybrid design save?
5. Set `--ctx 32768` and measure TTFT and decode speed. How much slower is it
   than 8K? Is the slowdown linear?
6. Read the LFM3 release blog and model card. Which claims can you verify with
   the GGUF and the benchmark?

---

## Key takeaway

LFM3 is a tri-hybrid: convolutions for cheap local mixing, sliding attention for
local context, and full attention for global context. Only 11 of 24 layers have
a KV cache, and only 6 keep the full context. That is why a 1.7B model can
support a 256K window on a laptop, and why the KV estimate is not the naive
`layers × context × heads` number.

Next: [07 - Serving](07-serving.md).
