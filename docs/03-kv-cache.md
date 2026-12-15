# 03 - KV cache: why context costs memory

The KV cache is the single most important data structure in LLM inference. It
turns a quadratic recomputation into a linear scan, and it is the main reason
long contexts are expensive.

This note builds the idea from attention math, then applies it to LFM3's hybrid
architecture.

---

## Attention refresher

For each token position, a transformer computes:

```
q = x W_q        (query: what am I looking for?)
k = x W_k        (key: what do I contain?)
v = x W_v        (value: what do I offer?)
score = q · k / sqrt(head_dim)
weights = softmax(score over allowed positions)
output = sum(weights * v)
```

For causal attention, position `t` attends to positions `0..t`. When generating
token `t+1`, the query is new, but the keys and values for `0..t` are unchanged.
Recomputing them every step would be wasteful.

**Cache the keys and values.** That is the KV cache. Each decode step:

1. compute K/V for the one new token,
2. append them to the cache,
3. attend over the cached K/V,
4. produce logits and sample.

Now each step is O(context) attention work instead of O(context²) projection
work. The cache trades memory for time.

---

## The memory formula

For one attention layer, per token:

```
bytes = 2 * n_kv_heads * head_dim * bytes_per_element
```

The 2 is for K and V. `n_kv_heads` is the number of key/value heads (not query
heads). With grouped-query attention (GQA), several query heads share one KV
head, which shrinks the cache.

For all attention layers:

```
total_bytes = bytes_per_token_per_layer * ctx * n_attention_layers
```

At generation time, each live sequence owns a cache. With `N` concurrent
sequences, multiply by `N` (plus allocator overhead).

### LFM3-1.7B numbers

From `ilab inspect`:

- 16 query heads, **4 KV heads**, head_dim 128,
- 11 attention layers (6 global + 5 sliding),
- f16 KV cache by default.

Per token per attention layer:

```
2 * 4 * 128 * 2 = 2,048 bytes = 2 KiB
```

At 8,192 context, if all 11 layers kept full context:

```
2 KiB * 8,192 * 11 = 176 MiB
```

But LFM3 is hybrid. The 5 sliding layers keep only 256 tokens each, and the 13
convolution layers keep no KV cache. Effective token-slots:

```
6 * 8,192 + 5 * 256 = 50,432
```

Effective cache:

```
2 KiB * 50,432 = 98.5 MiB
```

At the full 262,144-token context:

```
6 * 262,144 + 5 * 256 = 1,574,144 token-slots
1,574,144 * 2 KiB ≈ 3.0 GiB
```

That is still large, but far better than a conventional 24-layer transformer
with full attention, which would need roughly 11 GiB for the same context at
this head configuration. This is the point of LFM3's tri-hybrid design.

Run:

```powershell
.venv\Scripts\ilab inspect
.venv\Scripts\ilab kv --ctx 8192
.venv\Scripts\ilab kv --ctx 262144
```

---

## GQA: sharing KV heads

LFM3 has 16 query heads but only 4 KV heads. Each KV head is shared by 4 query
heads. Attention still computes 16 query projections, but the cache stores only
4 K/V heads.

Without GQA, the cache would be 4x larger:

```
2 * 16 * 128 * 2 = 8 KiB per token per layer
```

GQA is a quality/memory trade-off. It is now standard in small and large models
alike.

---

## LFM3's hybrid layers

`ilab inspect` shows the layer map:

```
L0 conv   L1 conv    L2 full   L3 conv   L4 slide   L5 conv
L6 full   L7 conv    L8 slide   L9 conv   L10 full  L11 conv
L12 slide L13 conv   L14 full  L15 conv   L16 slide L17 conv
L18 full  L19 conv   L20 slide L21 conv   L22 full  L23 conv
```

- **13 convolution layers** - local mixing with a short convolution and a
  7-timestep state. No K/V cache.
- **5 sliding attention layers** - each token attends only to the recent 256
  tokens. Cache capped at 256 per sequence.
- **6 full attention layers** - the only layers that keep the entire context.

The convolution layers are cheap and parallel-friendly on CPUs. The sliding
layers capture local structure. The global layers handle long-range
dependencies. The result is a model that supports a huge context with a
fraction of the KV memory.

Caveat: this is architecture-specific. The formulas generalize, but the layer
pattern does not. `ilab inspect` derives the pattern from GGUF metadata and
tensor names rather than hard-coding it.

---

## Naive allocation vs. paged allocation

A naive engine reserves `max_context` KV slots for every request when it
arrives. If four requests each reserve 8,192 tokens but only use 512, you pay
for 32K slots and waste most of them.

A paged engine allocates fixed-size blocks on demand. Each sequence has a
**block table** mapping logical positions to physical blocks. Blocks can be
non-contiguous, so there is no need to find a contiguous run. The last block is
usually partially empty; that is internal fragmentation.

`ilab kv --demo` simulates both:

```powershell
.venv\Scripts\ilab kv --demo --ctx 8192 --sequences 4 --tokens-per-seq 512
```

You will see:

- a timeline of admissions, decodes, and completions,
- blocks used vs. capacity,
- live tokens vs. allocated slots,
- internal waste,
- a naive-vs-paged memory comparison.

The simulator is intentionally small. It is a teaching model, not llama.cpp's
actual allocator. But the ideas match vLLM's PagedAttention and llama.cpp's
slot-based cache management.

### Why paging helps

1. **No contiguous allocation** - avoids external fragmentation.
2. **On-demand growth** - short requests do not reserve the full context.
3. **Sharing** - prefix blocks can be shared between requests (copy-on-write in
   vLLM; prompt caching in llama.cpp).
4. **Preemption** - a sequence can be swapped out and resumed later.

The cost is indirection: attention kernels must gather K/V from blocks. That is
a small price for much better memory utilization.

---

## Continuous batching

Static batching waits for a batch of requests, runs them together until all
finish, then starts the next batch. A short request is stuck behind a long one.

Continuous batching schedules at the **token step** level: when a sequence
finishes, a waiting request can join the next decode step. This keeps the
accelerator busy and reduces queueing latency.

On a 2-core CPU, continuous batching still helps aggregate throughput, but
per-request latency suffers as more sequences share the cores. The benchmark
shows this directly.

---

## KV cache data types

By default the cache is f16. You can quantize it:

```powershell
llama-server ... --cache-type-k q8_0 --cache-type-v q8_0
```

This halves (or better) KV memory at some quality cost. The lab's `ServerConfig`
has `cache_type_k` and `cache_type_v` fields; `ilab kv` estimates f16 by
default.

KV quantization is separate from weight quantization. Weights are quantized
once, offline. The KV cache is quantized at runtime, and its size scales with
context and concurrency.

---

## Exercises

1. Compute the KV cache size at 4K, 8K, and 32K context using the formula. Check
   against `ilab inspect --ctx N`.
2. If you halve `head_dim`, what happens to KV size? What about doubling
   `n_kv_heads`?
3. Run `ilab kv --demo --budget-mb 16`. Which requests stall? Why?
4. Compare 1, 2, and 4 concurrent sequences with `ilab kv --sequences N`. How
   does the paged saving change?
5. Read `src/inference_lab/kv_cache.py`. Find the point where a sequence stalls
   because no block is free. What policy would you add to avoid deadlock?
6. If context is 8K and you have 1 GiB of KV budget, how many concurrent
   sequences fit at f16? At q8_0?

---

## Key takeaway

The KV cache stores the keys and values of past tokens so decode does not
recompute them. Its size is proportional to context length, KV heads, head
dimension, and concurrency. LFM3 reduces it with convolutions and sliding
windows, but long contexts are still expensive. Paging and continuous batching
make the memory usable.

Next: [04 - Sampling](04-sampling.md).
