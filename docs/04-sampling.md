# 04 - Sampling: from logits to the next token

The model does not output words. It outputs **logits**: one raw score per
vocabulary token. Sampling is the process that turns those scores into a single
token ID. It is where most of the "creativity" knobs live.

---

## Logits -> probabilities

Softmax converts logits `z` into probabilities:

```
p_i = exp(z_i / T) / sum_j exp(z_j / T)
```

`T` is temperature. It rescales logits before the exponential:

- `T = 0`: greedy; the largest logit gets all the mass.
- `T < 1`: sharper; the top token dominates.
- `T = 1`: the model's raw distribution.
- `T > 1`: flatter; low-probability tokens get more chances.

Softmax is numerically stabilized by subtracting the maximum logit before
exponentiation. The implementation is in `src/inference_lab/sampling.py`.

---

## The filter pipeline

A typical sampler applies several filters before drawing:

```
logits
  -> repetition penalty
  -> temperature
  -> top-k
  -> top-p
  -> min-p
  -> renormalize
  -> sample
```

The order can vary between engines. llama.cpp has its own chain. The concepts
are what matter.

### Top-k

Keep the `k` highest-probability tokens, zero the rest, renormalize.

- `k = 1` is greedy.
- `k = 50` is a common default.
- `k = 0` disables the filter.

Top-k bounds the candidate set, but it does not adapt to the shape of the
distribution. If the top token has 99% mass, keeping 50 tokens still wastes
work; if the distribution is flat, 50 may be too few.

### Top-p (nucleus)

Sort tokens by probability, keep the smallest prefix whose cumulative mass
reaches `p`, zero the rest, renormalize.

- `p = 0.9` keeps the "nucleus" that accounts for 90% of the mass.
- `p = 1.0` disables the filter.

Top-p adapts to the distribution: sharp distributions keep few tokens, flat
ones keep more. It is usually combined with a mild temperature.

### Min-p

Keep tokens whose probability is at least `min_p * max_probability`.

- `min_p = 0.05` drops tokens less than 5% as likely as the top token.
- `min_p = 0` disables the filter.

Min-p is relative to the top token, so it adapts to confidence. It is popular
for local models because it preserves diversity when the model is uncertain and
trims aggressively when it is confident.

### Repetition penalty

Penalize tokens that already appeared in the recent context. llama.cpp's
convention:

```
if logit > 0: logit /= penalty
else:         logit *= penalty
```

A penalty above 1 pushes seen tokens down. Too high a penalty causes awkward
paraphrasing and broken syntax. Too low allows loops.

The window (`repeat_last_n`) matters: penalizing the entire context can punish
necessary repeated words like "the" or variable names. LFM3's default is 64
tokens.

---

## Greedy is not "no sampling"

At `temperature = 0`, the engine picks the argmax. That is deterministic given
the same prompt and weights (modulo floating-point nondeterminism and batching).
It is useful for reproducibility, classification, and extracting a single
answer.

But greedy can loop, and it cannot explore. For chat, a small temperature plus
filters usually feels better.

---

## Seeds and reproducibility

A seed initializes the pseudo-random number generator used to draw from the
distribution. Same seed + same prompt + same parameters + same engine version
usually gives the same output. Change any of those and it can diverge.

The lab sets a fixed seed in sampling experiments where comparison matters, and
lets the server choose a random seed otherwise.

Note: concurrency and batching can change floating-point accumulation order, so
"same seed" is not a hard guarantee across different batch compositions.

---

## LFM3's recommended settings

The model card recommends:

| Use case | Temperature | Top-k | Top-p | Repetition penalty |
|---|---:|---:|---:|---:|
| General chat | 0.1 | 50 | 0.95 | 1.1 |
| Math / STEM | 1.0 | 20 | 0.95 | 1.1 |

The lab defaults to the general-chat settings. For math, thinking may also be
enabled (`/think on`), but it will be slow on a CPU.

These are starting points, not laws. Prompt style, system prompt, and task
difficulty all interact with sampling.

---

## Inspecting the distribution

`ilab sample inspect` asks the server for the top-N next-token probabilities,
then applies the lab's own filters and sampler:

```powershell
.venv\Scripts\ilab sample inspect "The capital of France is" --top-n 20
```

You will see:

- token, logprob, probability, and a bar chart,
- the top-N mass (how much probability the displayed candidates cover),
- entropy in bits,
- what each filter configuration keeps,
- a sampled token for each configuration.

The server returns probabilities for the top candidates only. The lab
renormalizes over them for display. That is an approximation, but it is enough
to see how filters reshape the distribution.

### Reading entropy

Entropy measures uncertainty:

- 0 bits: one token has all the mass.
- 1 bit: roughly two equally likely choices.
- Higher: flatter, more uncertain.

Low temperature lowers entropy. Top-k/top-p/min-p also lower entropy by
truncating the tail. If entropy collapses to 0, the model is effectively
greedy.

---

## Synthetic experiments

No model needed:

```powershell
.venv\Scripts\ilab sample synthetic
```

This uses a fixed 12-token logit vector and shows:

- greedy vs. temperature,
- top-k, top-p, min-p,
- combined filters,
- entropy and the sampled token for each.

The implementation is in `src/inference_lab/sampling.py`, about 150 lines. Read
it, change the synthetic logits, and rerun.

---

## Sweeping real prompts

```powershell
.venv\Scripts\ilab sample sweep "Write a haiku about a CPU." --max-tokens 64
```

This runs the same prompt under several configurations with a fixed seed:

- greedy,
- LFM3 general,
- balanced,
- creative,
- top-p only,
- min-p only,
- greedy + repetition penalty.

Look at the replies and decode tok/s. The creative setting is not "better"; it
is different. Sampling is a design choice.

---

## Common pitfalls

1. **Temperature 0 with top-p** - top-p is irrelevant when the distribution is
   a single point. The server may still accept both.
2. **Top-p too low on a small model** - truncates valid alternatives and makes
   output repetitive.
3. **Repetition penalty too high** - destroys names, code identifiers, and
   repeated formatting.
4. **Changing multiple knobs at once** - you cannot tell what caused the
   difference.
5. **Judging from one sample** - sampling is stochastic. Run several seeds.
6. **Assuming seed determinism across engines** - different implementations,
   versions, or batch sizes can diverge.

---

## Exercises

1. Run `ilab sample synthetic`. Which filter changes entropy the most? Why?
2. In `sample inspect`, compare temperature 0.1 and 1.0. How does the top
   token's probability change?
3. Set `min_p` to 0.5 and `top_p` to 1.0. How many candidates survive? Explain.
4. Run `sample sweep` twice with the same seed. Which variants are
   deterministic? Which are not?
5. Open `sampling.py` and implement a `typical_p` filter. What does it keep?
6. Find a prompt where greedy loops. Try repetition penalty 1.1 and 1.3. Which
   fixes the loop without breaking the text?

---

## Key takeaway

Logits become probabilities through softmax; temperature and truncation filters
reshape that distribution; a seeded RNG picks one token. Greedy is deterministic
but can loop. The model's recommended settings are a starting point, and the
right configuration depends on the task.

Next: [05 - Quantization](05-quantization.md).
