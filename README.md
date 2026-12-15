# Inference Lab

A hands-on local LLM inference lab, built for **learning by poking at every layer**.

You will run **LFM3-1.7B** (Liquid AI's 2026 hybrid model) on your CPU with
**llama.cpp**, then gradually open the black box: tokenization, prefill vs.
decode, KV cache, sampling, quantization, batching, and serving metrics.

The machine this was built for is modest on purpose:

| | |
|---|---|
| CPU | Intel i3-1115G4, 2 cores / 4 threads |
| RAM | 8 GB |
| GPU | Intel UHD integrated (CPU inference only) |
| Model | LFM3-1.7B-Instruct, Q4_K_M (1.02 GiB) |

If it runs here, it runs almost anywhere.

---

## Quick start

```powershell
# 1. Create the environment
uv venv --python 3.11
uv pip install -e ".[dev]"

# 2. Download llama.cpp + the model (about 1.1 GB, one time)
.venv\Scripts\ilab setup

# 3. Check what the GGUF file is made of
.venv\Scripts\ilab inspect

# 4. Chat
.venv\Scripts\ilab chat
```

No `uv`? Use `python -m venv .venv` and `pip install -e ".[dev]"`.

> **Windows note:** llama.cpp is a separate native binary. `ilab setup`
> downloads a prebuilt CPU build into `vendor/llama.cpp/` and the GGUF model
> into `models/`. Both directories are gitignored.

---

## What you will learn

1. **The stack** - GGUF → llama.cpp → HTTP server → Python client.
2. **Tokens** - BPE, vocabularies, special tokens, chat templates, context limits.
3. **Prefill vs. decode** - why the first token is slow and later tokens are fast.
4. **KV cache** - attention math, GQA, sliding windows, paged allocation, memory.
5. **Sampling** - logits, softmax, temperature, top-k, top-p, min-p, seeds.
6. **Quantization** - Q8 vs. Q4 vs. QAD, bits per weight, quality/speed trade-offs.
7. **Serving** - slots, continuous batching, concurrency, TTFT/TPOT/throughput.
8. **Measurement** - how to benchmark fairly, and what the numbers actually mean.

The docs are short concept notes. The labs are runnable experiments. The CLI is
the instrument panel.

---

## Commands

| Command | What it does |
|---|---|
| `ilab setup` | Download llama.cpp and the default model. |
| `ilab doctor` | Check binaries, model, RAM, and ports. |
| `ilab models` | List the model registry and what is downloaded. |
| `ilab download <key>` | Download another model (QAD, Q8, smaller LFM2.5). |
| `ilab inspect` | Parse the GGUF by hand: metadata, tensors, quant mix, KV estimate. |
| `ilab serve` | Run llama-server in the foreground. |
| `ilab chat` | Streaming chat REPL with live metrics and sliders. |
| `ilab tokens "text"` | Token-by-token breakdown with IDs and pieces. |
| `ilab sample` | Sampling sweep / next-token distribution inspector. |
| `ilab bench` | Decode, prefill, and concurrency benchmarks. |
| `ilab kv` | Paged KV-cache simulator and memory calculator. |
| `ilab wild` | Sampling-chaos tournament: one prompt, six unhinged personas, scored on wildness. |
| `ilab labs` | List the standalone lab scripts. |

Most commands auto-start a private server on a free port, then stop it. If you
already have `ilab serve` running, pass `--base-url http://127.0.0.1:8080` to
reuse it.

---

## A good first session (45 minutes)

1. **Meet the file** - `ilab inspect`
   Read the tensor list. Notice that only 11 of 24 layers have attention
   tensors. The other 13 are convolutions. That is why LFM3 is fast on CPUs.

2. **Meet the tokenizer** - `ilab tokens "Hello, world! 👋"`
   Then try code, JSON, and a long English sentence. Compare characters/token.

3. **Meet latency** - `ilab chat`
   Ask a question. Watch TTFT vs. tok/s. Then run `/stats` after the reply.

4. **Measure prefill and decode** - `ilab bench`
   Prefill throughput should be much higher than decode throughput. Ask why.

5. **See the cache** - `ilab kv --demo`
   A naive cache allocates the full context for every request. Paged allocation
   only uses what is needed. Watch the waste disappear.

6. **Read one concept note** - `docs/02-prefill-decode.md`
   Then re-run the benchmark and see if the numbers make sense.

---

## Project map

```
src/inference_lab/
  config.py      paths, model registry, server flags
  download.py    llama.cpp + GGUF downloads
  gguf.py        a from-scratch GGUF parser (header, metadata, tensors)
  server.py      llama-server process lifecycle
  client.py      OpenAI-compatible HTTP + SSE streaming client
  metrics.py     TTFT, TPOT, throughput, RSS sampling
  bench.py       benchmark suites
  sampling.py    softmax, top-k, top-p, min-p, repetition penalty
  kv_cache.py    paged KV-cache simulator
  chat.py        the REPL
  cli.py         command-line interface

docs/            short concept notes (start at 00)
labs/            numbered, runnable experiments
tests/           unit tests for the from-scratch pieces
vendor/          llama.cpp binaries (gitignored)
models/          GGUF weights (gitignored)
data/            logs and benchmark JSON (gitignored)
```

---

## Why llama.cpp (and not vLLM)?

vLLM is excellent for serving many concurrent requests on NVIDIA GPUs. It is
not a good fit for 8 GB of RAM, an integrated GPU, and Windows. llama.cpp is:

- CPU-first, with hand-written SIMD kernels and quantization formats;
- a single native binary plus a single model file;
- an OpenAI-compatible server with timings, slots, and metrics;
- small enough to read and experiment with.

We still study vLLM's key ideas - **paged KV cache** and **continuous batching** -
in the simulator and the concurrency benchmark.

---

## The model: LFM3-1.7B

LFM3 is a **tri-hybrid** architecture:

- 13 gated short-convolution layers,
- 5 sliding-window attention layers (256-token window),
- 6 global attention layers,
- 24 layers total, 2048 hidden size, GQA with 16 query / 4 KV heads,
- 128k vocabulary, 256k context, tied embeddings.

The convolution layers keep no KV cache at all. The sliding layers keep only
256 tokens. Only 6 layers keep the full context. That is why a 1.7B model can
support a 256k context without a 10 GB KV cache. `ilab inspect` computes this
from the GGUF metadata, and `docs/06-lfm3-architecture.md` explains it.

---

## Reference numbers

One measured run on the reference machine: LFM3 Q4_K_M, ctx 8192, threads 4,
parallel 4, llama.cpp b12050. The report is saved in
`data/benchmarks/bench-20261102-231719.json`.

| Workload | Result |
|---|---|
| Decode (64 tokens) | 11.6-13.7 tok/s, TTFT 555-624 ms |
| Prefill 128 / 512 / 1024 tokens | 75.9 / 74.9 / 77.8 prompt tok/s |
| 1 concurrent request | 12.5 aggregate tok/s, 5.10 s median latency |
| 2 concurrent requests | 13.3 aggregate tok/s, 9.57 s median latency |
| 4 concurrent requests | 18.6 aggregate tok/s, 13.68 s median latency |
| Peak server RSS | 1,954 MB |

Prefill is roughly 6x faster per token than decode. Concurrency 4 raises
aggregate throughput about 1.5x, but more than doubles per-request latency.
Your numbers will differ; treat these as a sanity check, not a target.

Run `ilab bench` to produce your own report.

---

## Ground rules

- **Measure, don't guess.** Every claim in the docs has a command behind it.
- **Change one variable at a time.** Sampling, thread count, context length,
  quantization: isolate them.
- **Keep notes.** Benchmark JSON is saved under `data/benchmarks/`; compare runs.
- **Read the source.** `gguf.py`, `sampling.py`, and `kv_cache.py` are small on
  purpose. They are the "build it yourself" half of the lab.

---

## License

Code: MIT (see [LICENSE](LICENSE)). Model weights: LFM Open License v1.0 (see
the model card on Hugging Face). llama.cpp: MIT.
