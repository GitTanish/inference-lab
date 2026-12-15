# 09 - Roadmap: what to build next

You have a working local inference stack. The next step is to build the pieces
yourself, one layer at a time. This roadmap is ordered by leverage: each project
makes the previous one less magical.

---

## Level 1: measure and explain

Before building, make sure you can explain the current numbers.

- [ ] Run every `ilab` command at least once.
- [ ] Read `docs/00` through `docs/08`.
- [ ] Run a benchmark at 2K, 8K, and 16K context. Explain the differences.
- [ ] Run decode with 1, 2, and 4 threads. Explain the scaling.
- [ ] Run concurrency 1, 2, and 4. Explain throughput vs. latency.
- [ ] Compute LFM3's KV cache by hand and compare with `ilab inspect`.
- [ ] Tokenize English, code, JSON, and emoji. Explain the differences.
- [ ] Compare Q4_K_M, QAD Q4_0, and Q8_0 on speed and quality.

If any item is unclear, reread the matching note and rerun the experiment.

---

## Level 2: build a tiny transformer

The best way to understand inference is to implement a small model and run it.

**Project: a NumPy GPT.**

- Token embedding + positional encoding.
- One transformer block: LayerNorm, causal self-attention, MLP, residuals.
- A tiny vocabulary and random weights (no training needed).
- Forward pass for a prompt.
- Greedy sampling.

Then add:

1. **KV cache** - store K/V per layer, append on each step, verify that cached
   and uncached outputs match.
2. **GQA** - use fewer KV heads than query heads; verify shapes.
3. **Batching** - process two sequences with padding and an attention mask.
4. **Paged cache** - replace contiguous per-sequence arrays with a block table.
5. **Sampling** - reuse `sampling.py` on the logits.

Start with `labs/04_attention.py`, which implements scaled dot-product attention
and a KV cache in NumPy. Extend it into a full block.

**Success criterion:** a 2-layer toy model generates coherent random text, and
the KV-cached forward pass matches the naive one numerically.

---

## Level 3: tokenizer from scratch

**Project: a byte-level BPE tokenizer.**

- Start with UTF-8 bytes.
- Count adjacent pairs in a corpus.
- Merge the most frequent pair.
- Repeat until the vocabulary reaches a target size.
- Implement encode and decode.
- Compare your tokenizer with LFM3's on the same text.

You will discover:

- why whitespace handling matters,
- why rare Unicode is expensive,
- why tokenization is a lossy compression of text,
- how vocabulary size trades off sequence length and embedding size.

**Success criterion:** encode/decode round-trips arbitrary UTF-8, and your
tokenizer produces plausible pieces on English and code.

---

## Level 4: quantization from scratch

**Project: implement a block quantizer.**

- Quantize a vector of floats to 4 bits with a per-block scale.
- Dequantize and measure mean squared error.
- Try symmetric vs. asymmetric quantization.
- Try 32-weight vs. 256-weight blocks.
- Compare with GGUF's Q4_0/Q4_K layout.

Then:

- quantize a small weight matrix,
- run a matrix multiply with dequantization on the fly,
- measure memory and speed vs. f16.

**Success criterion:** you can explain the bytes in a Q4_0 block and reproduce
the size formula.

---

## Level 5: serving experiments

**Project: a mini inference gateway.**

- Wrap llama-server with FastAPI or Flask.
- Add request queueing, timeouts, and concurrency limits.
- Expose `/health`, `/metrics`, and an OpenAI-compatible endpoint.
- Log TTFT, TPOT, and token counts per request.
- Add a simple load test.

Then:

- compare one slot vs. multiple slots,
- add prefix caching for a shared system prompt,
- implement admission control when the queue is full,
- measure goodput under a latency SLO.

**Success criterion:** a load test shows the throughput/latency trade-off, and
your gateway reports honest percentiles.

---

## Level 6: speculative decoding

**Project: draft-model speculation.**

- Use a small model (for example LFM2.5-350M) as a draft.
- Generate `k` draft tokens.
- Verify them with the main model in one forward pass.
- Accept the longest correct prefix.
- Measure the acceptance rate and speedup.

On a CPU, the overhead may outweigh the gain, especially with a 1.7B target.
That is a useful negative result: speculation helps when the target model is
much slower than the draft and memory bandwidth is the bottleneck.

**Success criterion:** you can explain when speculation helps and measure it.

---

## Level 7: structured output and tools

**Project: constrained generation.**

- Force JSON output with a grammar (llama.cpp supports GBNF grammars).
- Compare grammar-constrained decoding with prompt-only JSON.
- Add a tool-calling loop to the chat REPL.
- Validate tool arguments against a schema.

You will learn:

- how logits can be masked to enforce a grammar,
- why JSON mode is not the same as a schema,
- how chat templates encode tool calls,
- where latency goes in an agent loop.

**Success criterion:** the model reliably emits valid JSON for a schema, and
the tool loop handles errors.

---

## Level 8: retrieval and embeddings

**Project: a local RAG pipeline.**

- Embed documents with a small embedding model (llama.cpp supports embeddings).
- Store vectors in a local index (FAISS, sqlite-vec, or NumPy).
- Retrieve top-k chunks for a question.
- Feed them into LFM3's context.
- Measure answer quality and token usage.

You will learn:

- why chunking matters,
- how retrieval quality limits answer quality,
- how context length and KV memory interact,
- how to evaluate RAG without fooling yourself.

**Success criterion:** a small document set yields grounded answers with
citations, and you can measure retrieval recall.

---

## Level 9: multimodal LFM3

The LFM3 family includes vision, audio, omni, and decision models. Once you are
comfortable with text inference:

- try `LFM3-VL-2B-GGUF` with an image,
- try `LFM3-Audio-2B-GGUF` with a clip,
- compare the multimodal projector (`mmproj`) files,
- measure the extra prefill cost of image/audio tokens.

This is a natural extension of the same stack: the projector turns non-text
input into tokens, and the language model does the rest.

---

## Reading list

- **llama.cpp source** - start with `src/llama.cpp`, `ggml/src`, and the server
  examples. The code is dense but concrete.
- **vLLM PagedAttention paper** - "Efficient Memory Management for Large Language
  Model Serving with PagedAttention" (Kwon et al., 2023).
- **FlashAttention** - "FlashAttention: Fast and Memory-Efficient Exact
  Attention with IO-Awareness" (Dao et al., 2022).
- **GQA** - "GQA: Training Generalized Multi-Query Transformer Models from
  Multi-Head Checkpoints" (Ainslie et al., 2023).
- **GPT-2** - "Language Models are Unsupervised Multitask Learners" (Radford et
  al., 2019). Small enough to implement.
- **The LFM3 release blog and model card** - architecture and intended use.
- **Computer architecture** - a basic text on caches, memory bandwidth, and SIMD
  will make the performance numbers click. "Computer Organization and Design" by
  Patterson and Hennessy is a good start.

---

## Project ideas by time budget

**One evening:**

- Add p95 latency to the benchmark.
- Implement `typical_p` sampling.
- Add a `/save` transcript format that includes metrics.
- Compare four system prompts on the same task.

**One weekend:**

- Build the NumPy GPT with a KV cache.
- Write a BPE tokenizer.
- Build the mini gateway with load testing.
- Compare Q4_K_M, QAD, and Q8 on a 20-prompt evaluation set.

**One month:**

- Train a tiny model on a small corpus.
- Implement speculative decoding.
- Build a RAG pipeline with evaluation.
- Try the vision or audio LFM3 variants.

---

## How to know you understand it

You can explain, without notes:

- why prefill is faster per token than decode,
- why the KV cache exists and how big it is,
- why GQA saves memory,
- why LFM3's convolutions reduce KV cost,
- how temperature, top-k, top-p, and min-p differ,
- what quantization does to weights and why 5.05 bits/weight is not 4,
- why concurrency can raise throughput while lowering goodput,
- what TTFT, TPOT, and aggregate throughput measure.

If you can also build a small version of each, you are no longer a user of
inference. You are an engineer.

---

## A final note

The field moves quickly. Models, kernels, and formats will change. The
principles in this lab - tokens, attention, caches, sampling, quantization,
batching, measurement - are stable. Learn them on a small model, measure
everything, and you can pick up the next stack quickly.

Go build something.
