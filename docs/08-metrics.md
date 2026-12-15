# 08 - Metrics: measuring inference honestly

Inference numbers are easy to measure badly. A tok/s figure without context is
almost meaningless. This note defines the metrics the lab reports, how they are
computed, and how to compare runs fairly.

---

## The core metrics

### TTFT - time to first token

Wall-clock time from sending the request to receiving the first content token.
It includes:

- queueing,
- prompt processing (prefill),
- sampling the first token,
- network and server overhead.

TTFT is the metric users feel most in chat: it is the pause before anything
appears.

### TPOT - time per output token

Average time between output tokens after the first:

```
TPOT = (total_time - TTFT) / (completion_tokens - 1)
```

Inverse TPOT is decode tokens/s. TPOT is the right metric for streaming
smoothness. A low TTFT with high TPOT still feels slow.

### Decode tok/s

Output tokens divided by decode time. The server reports its own
`predicted_per_second` in `timings`; the client also computes an end-to-end rate.

### Prefill tok/s

Prompt tokens divided by prefill time. The server reports
`prompt_per_second`. This is a measure of prompt-processing throughput, not
generation speed.

### End-to-end tok/s

Completion tokens divided by total wall time. This includes TTFT, so it is lower
than decode tok/s for short responses. It is useful for batch jobs where total
time matters.

### Aggregate throughput

For concurrent requests, total output tokens across all requests divided by
wall time. It can rise even when per-request latency worsens.

### Goodput

Throughput of requests that meet a latency target (for example, TTFT < 1 s and
TPOT < 100 ms). A system can have high throughput and low goodput if most
requests miss the target.

### Percentiles

Means hide outliers. Report p50, p90, p95, p99 for latency. A single slow
request can dominate user experience. The lab's benchmark prints medians for
concurrency; extend it to percentiles for production-like analysis.

---

## Reference numbers

From the reference machine (i3-1115G4, 2 cores / 4 threads, 8 GB RAM, LFM3
Q4_K_M, ctx 8192, parallel 4):

| Suite | Result |
|---|---|
| Decode (64 tokens) | 11.6-13.7 tok/s, TTFT 555-624 ms |
| Prefill 128 tokens | 75.9 prompt tok/s |
| Prefill 512 tokens | 74.9 prompt tok/s |
| Prefill 1024 tokens | 77.8 prompt tok/s |
| Concurrency 1 | 12.5 aggregate tok/s, 5.10 s median |
| Concurrency 2 | 13.3 aggregate tok/s, 9.57 s median |
| Concurrency 4 | 18.6 aggregate tok/s, 13.68 s median |
| Peak server RSS | 1,954 MB |

These are one run on one machine. They are useful as a sanity check, not as a
universal benchmark. Your numbers will vary with background load, thermal
state, model version, and context size.

Notice:

- Prefill is ~6x faster per token than decode.
- Concurrency 4 raises aggregate throughput by ~1.5x but more than doubles
  median latency compared with concurrency 1.
- The 1.95 GB RSS includes weights, KV cache, compute buffers, and the server.

---

## How the lab computes metrics

### Streaming (chat, decode)

The client records `started` before the request and `first_token_at` when the
first delta arrives. It counts completion tokens from the final `usage` (or
falls back to events). Then:

```
TTFT = first_token_at - started
total = last_event - started
TPOT = (total - TTFT) / (tokens - 1)
e2e_tps = tokens / total
```

Server `timings` provide prefill and decode rates. The client prefers server
timings for `prefill_tps` and `decode_tps`, and uses wall time for TTFT and
total.

### Non-streaming (`/completion`)

There is no first-token timestamp, so the client cannot compute TTFT. It uses
server `timings` for prefill/decode and wall time for total. Prefill benchmarks
use this endpoint with `n_predict=1` to isolate prompt processing.

### Memory

`psutil.Process(pid).memory_info().rss` samples the server process. The peak is
the maximum over the benchmark. This is resident memory, not virtual memory.
It includes the memory-mapped weights that are actually faulted in.

### CPU

`psutil.Process(pid).cpu_percent()` samples CPU utilization. On a multi-core
machine, 100% means one core; 400% means four cores. The CPU percentage is
useful for spotting saturation, but it is not a substitute for wall-clock
latency.

---

## Benchmark methodology

The lab's benchmark tries to be honest:

1. **Warmup** - one small request before measuring, so model load and first-call
   allocation are excluded.
2. **Fixed prompts** - decode uses the same prompt; prefill uses controlled
   token lengths.
3. **Fixed seeds** - sampling is deterministic where possible.
4. **Cache control** - prefill sets `cache_prompt: false`; chat reuses prefixes.
5. **Multiple runs** - decode runs twice by default; use `--runs 3` or more for
   stability.
6. **One variable at a time** - thread count, context, concurrency, model.
7. **Report config** - the JSON includes CPU, RAM, llama.cpp build, model, and
   server flags.

The report is saved under `data/benchmarks/`. Keep the JSON files; comparing
runs over time is more informative than any single number.

---

## What can go wrong

### Background load

A browser, antivirus scan, or Windows Update steals CPU. Close what you can.
Check `ilab doctor` and Task Manager before a run.

### Thermal throttling

Laptops throttle under sustained load. The first run may be faster than the
fifth. Rest between runs or report the trend.

### Cache effects

The OS page cache, llama.cpp's prompt cache, and the CPU cache all affect
results. The first request after loading is not representative. Warm up.

### Tokenization differences

"128 tokens" in the benchmark is measured by the server's tokenizer. Different
models tokenize the same text differently, so compare prompt token counts, not
character counts.

### Batch composition

Concurrent requests change floating-point accumulation and cache behavior. A
single request benchmark does not predict concurrent performance.

### Measurement overhead

Streaming parsers, Python, and the terminal add overhead. The server timings
exclude some of it; wall-clock includes all of it. Report which one you use.

### Context length

Decode slows as context grows because attention scans more KV entries. A
benchmark at 2K context does not represent 32K. Always report context.

### Different llama.cpp builds

Kernels and defaults change between builds. Record the build tag. This lab pins
`b12050`.

---

## Reading a benchmark report

```powershell
.venv\Scripts\ilab bench --ctx 8192 --threads 4 --runs 3
```

The output has three tables:

- **decode**: prompt/output tokens, TTFT, decode tok/s, e2e tok/s, total time.
- **prefill**: prompt tokens, prefill ms, prefill tok/s.
- **concurrency**: level, requests, output tokens, aggregate tok/s, mean TTFT,
  median latency.

Look for:

- Is TTFT proportional to prompt tokens?
- Does decode tok/s change with context or concurrency?
- Does aggregate throughput scale with concurrency, or saturate?
- Does memory grow as expected?
- Are the numbers stable across runs?

If a number surprises you, form a hypothesis and run a controlled experiment.

---

## Exercises

1. Run decode with 1, 2, and 4 threads. Compute the speedup. Is it linear?
2. Run prefill at 128, 512, 1024, and 2048 tokens. Plot prefill tok/s vs.
   prompt length (on paper or in a spreadsheet). Is it flat?
3. Run concurrency 1, 2, 4. Compute aggregate throughput and median latency.
   Which would you choose for a chat app? For batch summarization?
4. Measure TTFT with and without a shared system prompt. How much does prefix
   caching save?
5. Run the same benchmark twice, 10 minutes apart. How much do the numbers
   move? What might explain the difference?
6. Add p95 latency to the concurrency benchmark. Which requests are outliers?

---

## Key takeaway

Report the metric that matches the question: TTFT for interactivity, TPOT for
streaming smoothness, aggregate throughput for batch capacity, goodput for SLA
compliance, RSS for memory. Always include the model, quantization, context,
threads, concurrency, and build. A number without context is a rumor.

Next: [09 - Roadmap](09-roadmap.md).
