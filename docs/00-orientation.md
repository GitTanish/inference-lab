# 00 - Orientation: what is local inference?

You are about to run a 1.7 billion parameter language model on a two-core
laptop CPU. That sounds impossible until you see how the pieces fit.

This note gives you the map. Later notes zoom into each box.

---

## The one-sentence version

A language model is a function that takes a sequence of **token IDs** and
returns a probability for every possible **next token ID**; inference is the
loop that picks one token, appends it, and repeats.

Everything else - the chat template, the server, the KV cache, the sampler - is
plumbing around that loop.

---

## The stack you are running

```
text
  │  chat template + tokenizer
  ▼
token IDs
  │  llama.cpp (C/C++ inference engine)
  ▼
logits ──► sampler ──► next token ID
  ▲                         │
  └──── KV cache ◄──────────┘
  │
  ▼
llama-server (HTTP + SSE + slots)
  │  OpenAI-compatible JSON
  ▼
Python client (this project)
```

Four layers, four kinds of code:

1. **Model file** - `models/LFM3-1.7B-Q4_K_M.gguf`. A header, metadata, a tensor
   directory, and quantized weights. `ilab inspect` reads it without loading the
   model.
2. **Native engine** - `vendor/llama.cpp/llama-server.exe`. Loads weights,
   allocates the KV cache, runs matrix multiplication on the CPU, samples
   tokens.
3. **Server** - exposes `/v1/chat/completions`, `/completion`, `/tokenize`,
   `/health`, `/metrics`, `/slots`. It keeps the model warm between requests.
4. **Client** - `src/inference_lab/client.py`. Sends HTTP requests and parses
   server-sent events. You can replace it with `curl` and get the same result.

The Python code does **not** implement the transformer. It implements the
experiments around the transformer: tokenization inspection, sampling from
logprobs, benchmark harnesses, and a KV-cache simulator. That is deliberate:
you can read the whole Python layer in an afternoon.

---

## The two phases of every response

When you ask a question, the model does two very different jobs:

**Prefill** - process the prompt. All prompt tokens are known at once, so the
engine can multiply big matrices in parallel. This is compute-heavy.

**Decode** - generate the answer one token at a time. Each new token depends on
all previous tokens, so the loop is serial. This is memory-bandwidth-heavy.

That is why the first token can take hundreds of milliseconds, while later
tokens arrive steadily. `TTFT` (time to first token) is mostly prefill;
`tok/s` during the rest of the stream is decode.

The **KV cache** is what makes decode affordable. Without it, every new token
would re-read the entire prompt and recompute attention for every previous
token. With it, the engine stores the keys and values it has already computed.

At 8,192 tokens of context, LFM3's cache is only about **98.5 MiB** because
most of its layers are convolutions or sliding-window attention. A conventional
transformer of the same size would need more.

---

## What "1.7B parameters" means

Each parameter is a learned weight. At 16-bit precision, 1.7 billion parameters
would be about 3.4 GB. The Q4_K_M file is about **1.02 GiB**, because most
weights are stored at roughly 4-6 bits each. `ilab inspect` shows the exact
mix.

The weights are read from disk (memory-mapped) and streamed through the CPU.
Decode speed is often limited by how fast the CPU can pull those weights from
RAM, not by arithmetic. A 2-core laptop is therefore a useful microscope: the
bottlenecks are visible.

---

## The first five commands

```powershell
.venv\Scripts\ilab doctor        # is everything installed?
.venv\Scripts\ilab inspect       # what is inside the GGUF?
.venv\Scripts\ilab tokens --demo # how does text become IDs?
.venv\Scripts\ilab chat          # talk to it, watch the metrics
.venv\Scripts\ilab bench         # measure prefill, decode, concurrency
```

Run them in that order. Do not worry about understanding every number yet.

`ilab chat` auto-starts a private server on a free port and stops it when you
quit. If you want to poke at the API yourself, run `ilab serve` in one terminal
and pass `--base-url http://127.0.0.1:8080` to other commands.

---

## A mental model of the machine

Imagine a very large lookup table with 1.7 billion knobs. You feed it a
sequence of token IDs. It produces one row of 128,000 numbers (logits), one per
vocabulary token. A sampler turns that row into a single ID. Append the ID and
repeat.

The model has no memory between requests except what is in the KV cache and the
conversation history you send. The "personality" is a combination of:

- the weights (trained),
- the chat template (how roles and thinking tags are formatted),
- the system prompt,
- the sampling parameters,
- the conversation history.

Change any one and the output changes. That is why the lab exposes all of them.

---

## What to expect on this hardware

These are measured on the reference machine (i3-1115G4, 2 cores / 4 threads,
8 GB RAM, CPU only):

| Metric | Rough value |
|---|---|
| Model load | 5-8 s |
| Server RSS at 2K context | ~1.6-1.9 GB |
| Prefill | 50-80 prompt tok/s |
| Decode | 11-15 output tok/s |
| TTFT for a short prompt | 0.4-1.0 s |

Your numbers will differ. Background apps, thermal throttling, and the context
size all matter. The point is to understand the *shape* of the numbers, not to
match them exactly.

---

## The learning loop

For every concept in this lab:

1. **Predict** what will happen.
2. **Run** the command.
3. **Observe** the number or output.
4. **Explain** it using the model in the note.
5. **Change one thing** and run it again.

If you skip step 5, you are reading, not learning.

The labs in `labs/` are standalone scripts for when you want to modify the
experiment itself. The CLI is for quick checks; the labs are for curiosity.

---

## Next

Read [01 - Tokens](01-tokens.md), then run:

```powershell
.venv\Scripts\ilab tokens "The quick brown fox jumps over the lazy dog."
```

Look at the pieces, not just the count. Ask: why is `' world'` one token but
`'Hello'` another? That question leads directly into BPE.
