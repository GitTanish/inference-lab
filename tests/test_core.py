"""Tests for the from-scratch pieces.

These are deliberately fast and deterministic. The GGUF integration test uses
the real model when it is present and skips otherwise.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from inference_lab.config import MODEL_REGISTRY, MODELS_DIR
from inference_lab.gguf import read_gguf
from inference_lab.kv_cache import (
    PagedKVCache,
    Sequence,
    memory_comparison,
    simulate,
)
from inference_lab.metrics import stats_from_timings
from inference_lab.sampling import (
    SamplerConfig,
    apply_repetition_penalty,
    distribution,
    entropy,
    min_p_filter,
    sample_token,
    softmax,
    top_k_filter,
    top_p_filter,
)
from inference_lab.wild import (
    CONTESTANTS,
    leaderboard,
    pick_winner,
    score_breakdown,
    wildness_score,
)

# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------


def test_softmax_is_a_distribution() -> None:
    probs = softmax(np.array([1.0, 2.0, 3.0]))
    assert probs.shape == (3,)
    assert probs.sum() == pytest.approx(1.0)
    assert np.all(probs >= 0)
    assert probs[2] > probs[1] > probs[0]


def test_softmax_zero_temperature_is_greedy() -> None:
    probs = softmax(np.array([0.2, 5.0, 1.0]), temperature=0.0)
    assert probs.tolist() == [0.0, 1.0, 0.0]


def test_temperature_flattens_distribution() -> None:
    logits = np.array([1.0, 2.0, 3.0])
    cold = entropy(softmax(logits, 0.5))
    hot = entropy(softmax(logits, 2.0))
    assert hot > cold


def test_top_k_keeps_exactly_k_tokens() -> None:
    probs = softmax(np.arange(10, dtype=float))
    filtered = top_k_filter(probs, 3)
    assert int(np.count_nonzero(filtered)) == 3
    assert filtered.sum() == pytest.approx(1.0)


def test_top_p_keeps_at_least_requested_mass() -> None:
    probs = softmax(np.array([4.0, 3.0, 2.0, 1.0, 0.0]))
    filtered = top_p_filter(probs, 0.9)
    assert filtered.sum() == pytest.approx(1.0)
    # The kept set is the smallest prefix whose original mass reaches p.
    kept = filtered > 0
    assert probs[kept].sum() >= 0.9


def test_min_p_uses_relative_threshold() -> None:
    probs = softmax(np.array([4.0, 3.0, 2.0, 1.0]))
    filtered = min_p_filter(probs, 0.5)
    assert filtered.max() > 0
    assert np.all(filtered[filtered > 0] >= probs.max() * 0.5)


def test_repetition_penalty_pushes_seen_tokens_down() -> None:
    logits = np.array([2.0, -2.0, 1.0])
    adjusted = apply_repetition_penalty(logits, [0, 1], 2.0)
    assert adjusted[0] < logits[0]
    assert adjusted[1] < logits[1]
    assert adjusted[2] == logits[2]


def test_seeded_sampling_is_reproducible() -> None:
    logits = np.array([0.1, 0.2, 0.3, 0.4])
    config = SamplerConfig(temperature=0.8, top_k=4, top_p=1.0, seed=123)
    first = sample_token(logits, config)
    second = sample_token(logits, config)
    assert first == second


def test_distribution_pipeline_returns_normalised_probs() -> None:
    logits = np.linspace(-2, 2, 20)
    config = SamplerConfig(
        temperature=0.9, top_k=10, top_p=0.9, min_p=0.05, repeat_penalty=1.0, seed=1
    )
    probs = distribution(logits, config)
    assert probs.sum() == pytest.approx(1.0)
    assert np.count_nonzero(probs) <= 10


# ---------------------------------------------------------------------------
# KV cache simulator
# ---------------------------------------------------------------------------


def test_paged_cache_allocates_and_frees_blocks() -> None:
    cache = PagedKVCache(capacity_blocks=4, block_size=4)
    sequence = Sequence("a", prompt_len=9, max_new_tokens=0)
    assert cache.admit(sequence, step=0)
    assert len(sequence.block_table) == 3
    assert cache.used_blocks == 3
    cache.free("a", step=1)
    assert cache.used_blocks == 0
    assert sequence.finished_step == 1


def test_paged_cache_rejects_when_pool_is_full() -> None:
    cache = PagedKVCache(capacity_blocks=1, block_size=4)
    assert cache.admit(Sequence("a", prompt_len=2, max_new_tokens=1))
    assert not cache.admit(Sequence("b", prompt_len=2, max_new_tokens=1))


def test_append_token_crosses_block_boundary() -> None:
    cache = PagedKVCache(capacity_blocks=2, block_size=4)
    sequence = Sequence("a", prompt_len=4, max_new_tokens=4)
    assert cache.admit(sequence)
    assert len(sequence.block_table) == 1
    assert cache.append_token("a")
    assert len(sequence.block_table) == 2
    assert cache.append_token("a")
    assert len(sequence.block_table) == 2


def test_append_token_stalls_when_out_of_blocks() -> None:
    cache = PagedKVCache(capacity_blocks=1, block_size=4)
    sequence = Sequence("a", prompt_len=4, max_new_tokens=4)
    assert cache.admit(sequence)
    assert not cache.append_token("a")
    assert sequence.generated == 0
    assert sequence.stalled_steps == 1


def test_simulation_completes_and_releases_every_block() -> None:
    requests = [
        Sequence("a", prompt_len=8, max_new_tokens=4, arrival_step=0),
        Sequence("b", prompt_len=8, max_new_tokens=4, arrival_step=1),
    ]
    snapshots, sequences, cache = simulate(requests, capacity_blocks=8, block_size=4)
    assert sequences["a"].finished_step is not None
    assert sequences["b"].finished_step is not None
    assert cache.used_blocks == 0
    assert snapshots[-1].active == []


def test_utilization_never_exceeds_one() -> None:
    requests = [
        Sequence("a", prompt_len=20, max_new_tokens=10, arrival_step=0),
        Sequence("b", prompt_len=7, max_new_tokens=6, arrival_step=0),
    ]
    snapshots, _, _ = simulate(requests, capacity_blocks=16, block_size=8)
    assert all(0 <= snapshot.utilization <= 1.0 for snapshot in snapshots)


def test_memory_comparison_shows_paged_savings() -> None:
    result = memory_comparison(
        kv_bytes_per_token=1024,
        context=8192,
        concurrent_sequences=4,
        paged_tokens_per_sequence=512,
        block_size=16,
    )
    assert result["naive_bytes"] == 4 * 8192 * 1024
    assert result["paged_bytes"] < result["naive_bytes"]
    assert result["saving_factor"] > 1


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def test_stats_from_server_timings() -> None:
    stats = stats_from_timings(
        timings={
            "prompt_n": 100,
            "prompt_ms": 2000.0,
            "prompt_per_second": 50.0,
            "predicted_n": 20,
            "predicted_ms": 2000.0,
            "predicted_per_second": 10.0,
        },
        usage={"prompt_tokens": 100, "completion_tokens": 20},
        wall_ms=4200.0,
        ttft_ms=500.0,
        completion_tokens_seen=20,
    )
    assert stats.prompt_tokens == 100
    assert stats.completion_tokens == 20
    assert stats.prefill_tps == pytest.approx(50.0)
    assert stats.decode_tps == pytest.approx(10.0)
    assert stats.tpot_ms == pytest.approx((4200.0 - 500.0) / 19)
    assert stats.e2e_tps == pytest.approx(20 / 4.2)


def test_stats_handle_missing_timings() -> None:
    stats = stats_from_timings(
        timings=None,
        usage={},
        wall_ms=1000.0,
        ttft_ms=None,
        completion_tokens_seen=5,
    )
    assert stats.completion_tokens == 5
    assert stats.ttft_ms is None
    assert stats.tpot_ms is None
    assert stats.decode_tps is None


# ---------------------------------------------------------------------------
# Wild tournament scoring
# ---------------------------------------------------------------------------


def test_wildness_rewards_diverse_text_over_repetition() -> None:
    diverse = "the pirate buried the treasure beneath a lighthouse during the storm"
    looping = "the the the the the the the the the"
    assert wildness_score(diverse) > wildness_score(looping)
    breakdown = score_breakdown(looping)
    assert breakdown["diversity"] == pytest.approx(1 / 9, abs=0.001)
    assert 0 <= breakdown["score"] <= 100


def test_wildness_empty_text_scores_zero() -> None:
    assert wildness_score("") == 0.0
    assert wildness_score("123 !!!") == 0.0


def test_contestants_span_greedy_to_unhinged() -> None:
    names = [c.name for c in CONTESTANTS]
    assert len(names) == len(set(names))
    assert all(0.0 <= c.temperature <= 2.0 for c in CONTESTANTS)
    assert all(0 < c.top_p <= 1.0 for c in CONTESTANTS)
    assert min(c.temperature for c in CONTESTANTS) == 0.0  # greedy control group
    assert max(c.temperature for c in CONTESTANTS) >= 1.5  # someone is unhinged


def test_leaderboard_and_winner_survive_a_meltdown() -> None:
    results = [
        {"contestant": "calm", "score": 40.0, "error": None},
        {"contestant": "melted", "score": 0.0, "error": "boom"},
        {"contestant": "wild", "score": 91.0, "error": None},
    ]
    assert [row["contestant"] for row in leaderboard(results)] == ["wild", "calm", "melted"]
    winner = pick_winner(results)
    assert winner is not None and winner["contestant"] == "wild"
    assert pick_winner([]) is None


# ---------------------------------------------------------------------------
# GGUF (integration; skipped if the model is not downloaded)
# ---------------------------------------------------------------------------

_MODEL_PATH = MODELS_DIR / MODEL_REGISTRY["lfm3-1.7b-q4"].filename


@pytest.mark.skipif(not _MODEL_PATH.exists(), reason="LFM3 GGUF is not downloaded")
def test_real_gguf_metadata_and_tensors() -> None:
    gguf = read_gguf(_MODEL_PATH)
    assert gguf.version == 3
    assert gguf.architecture == "lfm3"
    assert gguf.tensor_count == 287
    assert 1.7e9 < gguf.parameter_count < 1.8e9
    assert gguf.get("general.name") == "LFM3 1.7B"
    assert gguf.arch("block_count") == 24
    assert gguf.arch("context_length") == 262144
    assert gguf.arch("embedding_length") == 2048
    assert gguf.arch("attention.head_count") == 16
    assert len(gguf.attention_layers()) == 11
    assert len(gguf.get("tokenizer.ggml.tokens", [])) == 128000


@pytest.mark.skipif(not _MODEL_PATH.exists(), reason="LFM3 GGUF is not downloaded")
def test_real_gguf_kv_estimate() -> None:
    gguf = read_gguf(_MODEL_PATH)
    kv = gguf.kv_cache_bytes(ctx=8192, kv_dtype="f16")
    assert kv["attention_layers"] == 11
    assert kv["global_layers"] == 6
    assert kv["sliding_layers"] == 5
    assert kv["sliding_window"] == 256
    assert kv["head_dim"] == 128
    # 6 full layers + 5 layers capped at 256 tokens.
    assert kv["effective_ctx_bytes"] < kv["full_ctx_bytes"]
    assert 95 < kv["effective_ctx_bytes"] / 1024**2 < 105
    assert math.isclose(kv["bytes_per_token_all_layers"], 12.31 * 1024, rel_tol=0.01)
