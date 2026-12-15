"""Latency and throughput metrics.

The two numbers that matter most for interactive inference:

* TTFT - time to first token (dominated by prompt processing / prefill)
* TPOT - time per output token (dominated by memory bandwidth during decode)

The server also reports its own timings, which lets us separate client/network
overhead from engine time.
"""

from __future__ import annotations

import statistics
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Self

import psutil


@dataclass
class GenerationStats:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    ttft_ms: float | None = None
    total_ms: float = 0.0
    tpot_ms: float | None = None
    decode_tps: float | None = None
    e2e_tps: float | None = None
    prefill_tps: float | None = None
    prefill_ms: float | None = None
    decode_ms: float | None = None
    finish_reason: str | None = None
    server_timings: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def stats_from_timings(
    *,
    timings: dict[str, Any] | None,
    usage: dict[str, Any] | None,
    wall_ms: float,
    ttft_ms: float | None,
    completion_tokens_seen: int = 0,
) -> GenerationStats:
    timings = timings or {}
    usage = usage or {}

    prompt_tokens = int(usage.get("prompt_tokens") or timings.get("prompt_n") or 0)
    completion_tokens = int(
        usage.get("completion_tokens") or timings.get("predicted_n") or completion_tokens_seen or 0
    )

    stats = GenerationStats(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        ttft_ms=ttft_ms,
        total_ms=wall_ms,
    )

    if timings:
        stats.prefill_ms = float(timings.get("prompt_ms") or 0) or None
        stats.decode_ms = float(timings.get("predicted_ms") or 0) or None
        stats.prefill_tps = float(timings.get("prompt_per_second") or 0) or None
        stats.decode_tps = float(timings.get("predicted_per_second") or 0) or None
        stats.server_timings = dict(timings)

    if completion_tokens > 0:
        stats.e2e_tps = completion_tokens / (wall_ms / 1000) if wall_ms > 0 else None

    if ttft_ms is not None and completion_tokens > 1:
        generation_ms = max(wall_ms - ttft_ms, 0.001)
        stats.tpot_ms = generation_ms / (completion_tokens - 1)
        if stats.decode_tps is None:
            stats.decode_tps = 1000 / stats.tpot_ms

    return stats


def format_ms(value: float | None) -> str:
    if value is None:
        return "-"
    if value >= 1000:
        return f"{value / 1000:.2f}s"
    return f"{value:.0f}ms"


def format_rate(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.1f} tok/s"


def mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


class ProcessSampler:
    """Sample a process's RSS/CPU in a background thread."""

    def __init__(self, pid: int | None, interval: float = 0.25):
        self.pid = pid
        self.interval = interval
        self.samples: list[float] = []
        self.cpu_samples: list[float] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._process: psutil.Process | None = None

    def __enter__(self) -> Self:
        if self.pid is None:
            return self
        try:
            self._process = psutil.Process(self.pid)
            self._process.cpu_percent(None)  # prime the counter
        except psutil.Error:
            self._process = None
            return self
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        assert self._process is not None
        while not self._stop.is_set():
            try:
                self.samples.append(self._process.memory_info().rss / 1024**2)
                self.cpu_samples.append(self._process.cpu_percent(None))
            except psutil.Error:
                break
            self._stop.wait(self.interval)

    def __exit__(self, exc_type, exc, tb) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    @property
    def peak_rss_mb(self) -> float | None:
        return max(self.samples) if self.samples else None

    @property
    def avg_cpu_percent(self) -> float | None:
        return statistics.fmean(self.cpu_samples) if self.cpu_samples else None


class Stopwatch:
    def __init__(self):
        self.started = time.perf_counter()

    @property
    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self.started) * 1000
