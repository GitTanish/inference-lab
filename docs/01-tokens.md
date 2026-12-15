# 01 - Tokens: the model never sees text

A language model does not read characters. It reads **token IDs**: integers
that index a fixed vocabulary. The process of turning text into those IDs is
tokenization, and it shapes everything downstream: context length, speed, cost,
and even how well the model handles code or non-English text.

---

## From bytes to tokens

A tokenizer usually starts from **bytes** (UTF-8), then learns to merge frequent
byte sequences into larger units. This family of algorithms is called **BPE**
(byte-pair encoding). LFM3's tokenizer is a BPE-style tokenizer with a
128,000-token vocabulary.

The pipeline:

```
"Hello, world!"
  │ UTF-8 bytes
  ▼
48 65 6c 6c 6f 2c 20 77 6f 72 6c 64 21
  │ BPE merges
  ▼
["Hello", ",", " world", "!"]
  │ vocabulary lookup
  ▼
[35808, 20, 1530, 9]
```

The exact IDs are model-specific. A token is not a word, a character, or a
byte. It is whatever sequence of bytes the tokenizer learned to treat as a unit.

Why does `' world'` include the leading space? Because in English text, a space
followed by a word is an extremely common pattern. The tokenizer learned a
single token for it. This is also why token counts differ between `"world"` and
`" world"`.

---

## Try it

```powershell
.venv\Scripts\ilab tokens "Hello, world! 123"
.venv\Scripts\ilab tokens --demo
.venv\Scripts\ilab tokens --file README.md --max-tokens 40
```

`ilab tokens` shows, for every token:

- its index in the sequence,
- its vocabulary ID,
- the decoded piece,
- character and byte counts,
- progress through the text.

The "piece" is computed by detokenizing prefixes and taking the suffix. That
handles byte-level tokens that only become valid UTF-8 when combined.

Typical observations:

- English prose: ~3.5-4.5 characters per token.
- Code and JSON: ~2-3 characters per token; punctuation is expensive.
- Emoji and non-Latin scripts: often 1-3 tokens per visible character.
- Numbers: digits may be grouped, but long numbers can split unpredictably.

This is why a 4,000-token context is not 4,000 words. It might be 2,500-3,500
English words, or much less code.

---

## The vocabulary is part of the model

LFM3's vocabulary has 128,000 entries. The GGUF file stores:

- `tokenizer.ggml.tokens` - the token strings,
- `tokenizer.ggml.token_type` - normal, control, user-defined, etc.,
- `tokenizer.ggml.merges` - BPE merge rules (for some tokenizer types),
- special token IDs (BOS, EOS, padding),
- the chat template.

You can see the metadata with:

```powershell
.venv\Scripts\ilab inspect --metadata
```

The tokenizer and the weights are trained together. You cannot swap in a
different tokenizer without retraining or at least remapping the embedding
matrix.

### Special tokens

LFM3 uses ChatML-style markers:

| Token | Meaning |
|---|---|
| `<|im_start|>` | start of a message |
| `<|im_end|>` | end of a message |
| `<|endoftext|>` | end of text / padding-related |
| `<think>` ... `</think>` | optional reasoning trace |

The chat template turns a list of messages into a single string containing
these markers. The server applies the template for you when you call
`/v1/chat/completions`. If you call `/completion`, you must format the prompt
yourself.

A simplified chat prompt looks like:

```
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
What is a token?<|im_end|>
<|im_start|>assistant
```

The model then predicts the assistant's reply, token by token, until it emits
`<|im_end|>` or hits the token limit.

---

## Thinking tokens

LFM3 is trained to optionally emit a reasoning trace inside
`<think>...</think>`. Thinking is enabled by default by the model's chat
template. On a slow CPU, a long trace can dominate latency, so this lab turns it
off for normal chat:

```python
chat_template_kwargs={"enable_thinking": False}
```

You can toggle it in the REPL with `/think on` and `/think off`. When enabled,
llama-server can separate the trace into `reasoning_content` (with
`--reasoning-format auto`), and the CLI renders it in dim text.

Thinking is useful for math and multi-step problems. It is usually wasted
tokens for "say hello". Measure both.

---

## Context window, token budget, and truncation

The context window is the maximum number of tokens the model can attend to at
once. LFM3 supports up to 262,144 tokens, but this lab starts with 8,192 for
speed and memory. `ilab chat --ctx 4096` uses a smaller window.

The window includes:

- the system prompt,
- every previous user message,
- every previous assistant message,
- the new user message,
- the tokens the model is about to generate.

If the total exceeds the window, something must be dropped or the request
fails. The REPL estimates the prompt size and trims the oldest turns. That is a
simple policy, not a universal one. Production systems use summarization,
retrieval, or sliding windows.

Token budget arithmetic:

```
available_for_reply = context - prompt_tokens - safety_margin
```

If `prompt_tokens` is 7,900 and the context is 8,192, there is no room for a
useful reply. The model may still generate a few tokens, but quality suffers.
Watch `/tokens` in the REPL.

---

## Why tokenization affects performance

1. **Prefill cost** scales with prompt tokens. A prompt that tokenizes poorly is
   more expensive.
2. **Decode cost** scales with generated tokens. Verbose tokenization means
   more steps.
3. **Context capacity** is measured in tokens. Code and Unicode eat capacity
   faster.
4. **Quality** can change at token boundaries. Numbers, URLs, and identifiers
   are common failure points.

Try this experiment:

```powershell
.venv\Scripts\ilab tokens "The quick brown fox jumps over the lazy dog."
.venv\Scripts\ilab tokens "def add(a,b): return a+b"
.venv\Scripts\ilab tokens "你好，世界！👋"
```

Compute characters/token for each. Then ask the model to repeat a long number
and see whether it preserves every digit. Tokenization is one reason exact
digit copying is hard.

---

## Exercises

1. Tokenize the same sentence with and without a leading space. How many tokens
   change?
2. Tokenize a JSON object and an equivalent Python dict. Which is more
   token-efficient? Why?
3. Find a word that splits into three or more tokens. Can you guess why?
4. Ask the model to reverse a 10-character string. Try a string made of common
   words and one made of random characters. Compare.
5. Run `ilab tokens --file src/inference_lab/cli.py --max-tokens 30`. Estimate
   the full file's token count before running without `--max-tokens`.

---

## Key takeaway

Text is compressed into token IDs before the model sees it. Every later metric
- context usage, TTFT, tok/s, cost - is denominated in tokens, not characters.
When something feels slow or expensive, count the tokens first.

Next: [02 - Prefill and decode](02-prefill-decode.md).
