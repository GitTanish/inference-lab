# 02 - Prefill and decode: two different jobs

Every response has two phases. They use the same weights but stress different
parts of the machine. Understanding the split explains most latency numbers you
will see.

---

## The transformer in one paragraph

A transformer layer mixes information across token positions (attention) and
transforms each position independently (the feed-forward network). Attention
computes queries, keys, and values from the current hidden states:

```
Q = X W_q
K = X W_k
V = X W_v
attention = softmax(Q Kᵀ / sqrt(d)) V
```

For a causal model, position `t` may only attend to positions `0..t`. The model
then predicts a distribution over the next token from the final hidden state.

The important detail: to compute the output at position `t`, you need the keys
and values of all positions `0..t`. That is what the KV cache stores.

---

## Prefill: process the prompt in parallel

During prefill, all prompt tokens are known. The engine stacks them into a
matrix and performs large matrix multiplications. On a CPU, this is where
llama.cpp's SIMD kernels and multiple threads earn their keep.

Characteristics:

- **Parallel across tokens** (up to the batch size).
- **Compute-bound** on many machines: lots of multiply-adds per byte loaded.
- **One-time per prompt** (unless the prompt cache is reused).
- Produces the first output token and fills the KV cache for the prompt.

Prefill throughput is reported as **prompt tokens per second**. On the reference
i3-1115G4, it is roughly 50-80 tok/s for prompts of 128-2048 tokens. That sounds
slow compared with GPUs, but remember: those are tokens processed in parallel,
not generated one by one.

Why is it not thousands per second? Two cores, no AVX-512, and a 1.7B model
with 4-bit weights. The CPU is doing a lot of work per token.

---

## Decode: generate one token at a time

After prefill, the model has one new token. To generate the next one, it must:

1. compute the new token's query, key, and value,
2. append K/V to the cache,
3. attend to all cached positions,
4. run the feed-forward network,
5. produce logits,
6. sample one token,
7. repeat.

Only one token is processed per step, so the matrix multiplications are skinny.
The GPU or CPU is often waiting on memory: it must read the weights and the KV
cache for every token. This is why decode is **memory-bandwidth-bound** on most
hardware.

Decode throughput is reported as **output tokens per second**. Reference
numbers: 11-15 tok/s with 4 threads at 2K context.

---

## Why the first token is slow

Time to first token (TTFT) includes:

- queueing (if other requests are running),
- prompt processing (prefill),
- sampling the first token,
- network and server overhead.

For a short prompt on an idle server, TTFT is mostly prefill plus fixed
overhead. In the reference run, TTFT was about 0.55-1.0 s, while subsequent
tokens arrived at 11-15 tok/s (about 65-90 ms each).

If TTFT is much larger than expected, check:

- prompt length (tokens, not characters),
- whether the prompt cache was invalidated,
- concurrent requests,
- server startup or model loading (first request only).

---

## Arithmetic intensity: the roofline intuition

Arithmetic intensity is operations per byte moved. A matrix multiply with a
large batch has high intensity: each loaded weight is reused across many
tokens. A batch of one has low intensity: each weight is used once per token.

Prefill uses a large effective batch (the prompt), so it reuses weights well.
Decode uses a batch of one (per sequence), so it reuses weights poorly. That is
the core reason prefill is faster per token.

Batching multiple requests during decode raises the effective batch size and
improves aggregate throughput. That is the point of continuous batching. On a
2-core CPU, the gain is limited, but you can still see it:

| Concurrent requests | Aggregate tok/s | Median latency |
|---|---:|---:|
| 1 | 12.5 | 5.1 s |
| 2 | 13.3 | 9.6 s |
| 4 | 18.6 | 13.7 s |

Aggregate throughput rose 1.49x at 4 concurrent requests, while per-request
latency more than doubled. That is the classic throughput/latency trade-off.

---

## Measure it yourself

```powershell
# Decode only
.venv\Scripts\ilab bench --suite decode --max-tokens 64 --runs 2

# Prefill only
.venv\Scripts\ilab bench --suite prefill --ctx 8192

# Concurrency
.venv\Scripts\ilab bench --suite concurrency --concurrency 1,2,4
```

The benchmark saves a JSON report under `data/benchmarks/`. Compare runs by
changing one variable at a time: threads, context, prompt length, concurrency.

### A controlled experiment

Run decode with 1, 2, and 4 threads:

```powershell
.venv\Scripts\ilab bench --suite decode --threads 1
.venv\Scripts\ilab bench --suite decode --threads 2
.venv\Scripts\ilab bench --suite decode --threads 4
```

On a 2-core/4-thread CPU, 2 threads often match or beat 4 for decode because
hyperthreads share execution units. Prefill may benefit more from 4 threads
because it is compute-heavy. This is a great example of why "more threads" is
not automatically faster.

Note: the CPU has 2 physical cores and 4 logical threads (Intel Hyper-Threading).
llama.cpp's `--threads 4` uses all logical threads. Try `--threads 2` too.

---

## The prompt cache

llama-server can reuse KV cache entries for a shared prompt prefix. If you send
the same system prompt and history, the server may skip re-prefilling the
unchanged prefix. This is why the second request in a chat often has a lower
TTFT than the first.

The lab sends `cache_prompt: true` for chat requests. For prefill benchmarks, it
sets `cache_prompt: false` so each prompt is processed from scratch. Otherwise
you would measure cache hits, not prefill.

This is also a correctness issue: if the prefix changes, the cached entries are
invalid. The server tracks token sequences to decide what can be reused.

---

## Prefill and decode are not independent

They share the KV cache and the weights. A long prompt increases:

- prefill time,
- KV cache size,
- decode time per token (more attention work),
- memory pressure.

A long output increases:

- decode time (linear in output tokens),
- KV cache size (until the sequence ends),
- odds of hitting the context limit.

The server's `timings` object reports both phases separately:

```json
{
  "prompt_n": 128,
  "prompt_ms": 1690,
  "prompt_per_second": 75.9,
  "predicted_n": 64,
  "predicted_ms": 5500,
  "predicted_per_second": 11.6
}
```

The client uses these for `prefill_tps` and `decode_tps`, and measures wall-clock
TTFT separately. Server timings exclude some network overhead; client timings
include it.

---

## Exercises

1. Run decode with 1, 2, and 4 threads. Which is fastest? Does prefill prefer a
   different thread count?
2. Compare TTFT for a 100-token prompt and a 1,000-token prompt. Is the increase
   linear? Why might it be superlinear at very long contexts?
3. Run the same prompt twice with `cache_prompt` on and off. How much does the
   prefix cache save?
4. Look at a benchmark JSON file. Compute the ratio of prefill tokens/s to
   decode tokens/s. Explain the gap.
5. At 4 concurrent requests, aggregate throughput rises but latency worsens.
   For a chat app, which metric matters more? For a batch summarizer?

---

## Key takeaway

Prefill is parallel, compute-heavy, and produces the first token. Decode is
serial, memory-bandwidth-heavy, and produces the rest. TTFT is mostly prefill;
tok/s is decode. The KV cache is what makes decode possible without
recomputing the past.

Next: [03 - KV cache](03-kv-cache.md).
