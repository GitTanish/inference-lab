# 07 - Serving: what llama-server adds

Running `llama-cli` generates text in a terminal. Serving turns the model into a
long-lived process that many requests can share. That adds lifecycle
management, HTTP, batching, slots, caching, and metrics.

This lab uses `llama-server` because it is small, native, and exposes the
internals we want to study.

---

## Process lifecycle

```powershell
.venv\Scripts\ilab serve --ctx 8192 --threads 4 --parallel 1
```

What happens:

1. The executable loads the GGUF and memory-maps the weights.
2. It allocates the KV cache for `--ctx-size` tokens.
3. It starts an HTTP server on `127.0.0.1:8080`.
4. It waits for requests, keeping the model warm.
5. On Ctrl+C, it frees memory and exits.

The first request is slower because of warmup and cache allocation. Subsequent
requests reuse the loaded weights.

Most lab commands auto-start a private server on a free port and stop it when
done. This keeps experiments isolated. For interactive API work, run `ilab
serve` in one terminal and reuse it with `--base-url`.

---

## The HTTP surface

llama-server exposes an OpenAI-compatible API plus native endpoints:

| Endpoint | Purpose |
|---|---|
| `GET /health` | readiness (`200` when the model is loaded) |
| `GET /props` | model, context, chat template, default sampling |
| `POST /tokenize` | text -> token IDs |
| `POST /detokenize` | token IDs -> text |
| `POST /v1/chat/completions` | chat with template, streaming or not |
| `POST /completion` | raw prompt completion, timings, top probabilities |
| `GET /slots` | per-slot state (when enabled) |
| `GET /metrics` | Prometheus metrics (with `--metrics`) |
| `GET /v1/models` | OpenAI-compatible model list |

Check readiness:

```powershell
curl.exe http://127.0.0.1:8080/health
```

Ask for a completion:

```powershell
curl.exe http://127.0.0.1:8080/v1/chat/completions `
  -H "Content-Type: application/json" `
  -d '{\"messages\":[{\"role\":\"user\",\"content\":\"Say hi\"}],\"max_tokens\":16}'
```

PowerShell quoting is awkward. The Python client is easier:

```python
from inference_lab.client import LlamaClient

with LlamaClient("http://127.0.0.1:8080") as client:
    result = client.chat([{"role": "user", "content": "Say hi"}], max_tokens=16)
    print(result.text)
```

---

## Streaming with SSE

Streaming uses **server-sent events** (SSE). The response is a sequence of
lines:

```
data: {"choices":[{"delta":{"content":"Hello"}}]}
data: {"choices":[{"delta":{"content":"!"}}]}
data: [DONE]
```

The client reads line by line and yields text deltas. This is how the REPL
prints tokens as they arrive.

Why stream?

- The user sees progress immediately.
- TTFT can be measured separately from total latency.
- Long generations feel faster even if total time is the same.

`src/inference_lab/client.py` implements the parser. It handles keepalive
comments (`: ping`), multiple chunks, and the final `[DONE]` marker. The server
also sends `usage` and `timings` in the stream when requested; the client uses
them for metrics.

---

## Slots and parallel requests

`--parallel N` creates `N` server slots. Each slot can hold one conversation
and its KV cache. The total context is divided among slots:

```
per_slot_context = ctx_size / parallel
```

For example, `--ctx 8192 --parallel 4` gives about 2,048 tokens per slot. The
lab's concurrency benchmark uses this to run 4 requests at once.

On a 2-core CPU, 4 slots do not mean 4x speed. They mean 4 requests share the
cores. Aggregate throughput may rise, per-request latency usually worsens. That
trade-off is the point of the concurrency experiment.

If a request is longer than the per-slot context, it is rejected or truncated
depending on the endpoint and settings. Always check `ctx / parallel`.

---

## Continuous batching

The server schedules decode steps across active slots. When one sequence
finishes, a waiting request can join. This is continuous batching at the server
level.

The lab does not implement the scheduler; it measures its effects. Run:

```powershell
.venv\Scripts\ilab bench --suite concurrency --concurrency 1,2,4 --ctx 8192
```

Watch aggregate tok/s and median latency. The server is doing the batching; the
client is just sending concurrent requests.

---

## Prompt caching

llama-server can reuse KV cache entries for a shared prefix. Chat requests with
the same system prompt and history benefit. The lab sends `cache_prompt: true`
for chat and streaming.

Two consequences:

1. **Warm chats are faster.** The first turn prefills the system prompt; later
   turns reuse it.
2. **Benchmarks must control for it.** Prefill benchmarks set
   `cache_prompt: false` so each prompt is processed from scratch.

If you change the system prompt or history, the prefix changes and the cache is
invalidated. This is expected.

---

## Chat templates and reasoning

`--jinja` enables the model's Jinja chat template. The template handles:

- ChatML roles (`system`, `user`, `assistant`),
- tool calls,
- thinking tags,
- `enable_thinking` / `preserve_thinking` variables.

The lab passes:

```json
{"chat_template_kwargs": {"enable_thinking": false}}
```

to disable the reasoning trace for normal chat. With thinking enabled and
`--reasoning-format auto`, llama-server can put the trace in
`reasoning_content`. The client renders it separately.

The template is part of the model file. Different models need different
templates. If a model's chat template is missing, the server falls back to a
generic format, which may produce poor results.

---

## Metrics and observability

With `--metrics`, `GET /metrics` returns Prometheus text. It includes counters
and gauges for requests, tokens, slots, and latency. The lab's benchmark also
samples the server process's RSS and CPU with `psutil`.

Useful observability questions:

- Is the server ready? `/health`.
- How many slots are busy? `/slots`.
- How much memory is resident? process RSS.
- How many tokens were prefilled/generated? response `timings` and `usage`.
- Is the cache hitting? compare TTFT with and without prefix reuse.

The server log is written to `data/logs/server-*.log` by default. It contains
the loaded model, context size, slot count, and any errors. When a command
fails, check the log tail.

---

## Security and scope

The server binds to `127.0.0.1` by default. It has no authentication. Do not
bind it to `0.0.0.0` on an untrusted network.

This is a learning setup, not a production service. There is no rate limiting,
no multi-tenant isolation, no TLS, and no request queue beyond the slots. For
production, you would add a gateway, authentication, observability, and a
proper deployment platform.

---

## Exercises

1. Start `ilab serve`, then hit `/health`, `/props`, and `/v1/models` with
   `curl.exe`. What does `/props` tell you about the context and template?
2. Send a streaming request with `curl.exe -N`. Watch the SSE lines arrive.
3. Start with `--parallel 2` and send two concurrent requests. Compare with
   sequential requests.
4. Change the system prompt between two turns. Does TTFT increase? Why?
5. Enable `/metrics` and scrape it during a benchmark. Which metric moves most?
6. Inspect the server log after a failed request. What information is there?

---

## Key takeaway

llama-server turns a model file into a warm, reusable HTTP service. It adds
templates, tokenization, slots, batching, prefix caching, streaming, and
metrics. The Python client is thin on purpose: once you understand the HTTP
surface, you can replace it with `curl`, another language, or your own app.

Next: [08 - Metrics](08-metrics.md).
