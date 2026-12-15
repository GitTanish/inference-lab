# Inference Lab - concept notes

These notes are short on purpose. Read one, run the matching command, then open
the source file that implements it. The goal is not to memorize definitions; it
is to build a mental model you can test.

| # | Note | Question it answers | Try it |
|---|------|---------------------|--------|
| 00 | [Orientation](00-orientation.md) | What is actually happening when I "run a model"? | `ilab doctor` |
| 01 | [Tokens](01-tokens.md) | Why is text chopped up before the model sees it? | `ilab tokens --demo` |
| 02 | [Prefill and decode](02-prefill-decode.md) | Why is the first token slow and the rest faster? | `ilab bench --suite decode` |
| 03 | [KV cache](03-kv-cache.md) | Why does long context need so much memory? | `ilab kv --demo` |
| 04 | [Sampling](04-sampling.md) | How does a probability distribution become a word? | `ilab sample synthetic` |
| 05 | [Quantization](05-quantization.md) | How can a 1.7B model fit in about 1 GB? | `ilab inspect` |
| 06 | [LFM3 architecture](06-lfm3-architecture.md) | Why does this model have convolutions? | `ilab inspect --tensors` |
| 07 | [Serving](07-serving.md) | What does llama-server add on top of the model? | `ilab serve` |
| 08 | [Metrics](08-metrics.md) | What do TTFT, TPOT, and tok/s really measure? | `ilab bench` |
| 09 | [Roadmap](09-roadmap.md) | What should I build next? | `ilab labs` |

Suggested order: 00 -> 01 -> 02 -> 03 -> 04 -> 05 -> 06 -> 07 -> 08.
The sidebar order matters less than the habit: **change one variable, measure,
write down what happened.**
