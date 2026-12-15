"""A tiny paged KV-cache simulator.

The real thing lives inside llama.cpp (and vLLM). This model is simplified but
keeps the important ideas:

* the KV cache is a pool of fixed-size blocks;
* each sequence has a block table instead of one contiguous allocation;
* blocks are allocated on demand as tokens are generated;
* the last block of a sequence is usually partially empty (internal waste);
* when the pool is full, new requests wait (admission control) or running
  requests must be preempted.

Run `ilab kv --demo` to see a timeline.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field


@dataclass
class Sequence:
    seq_id: str
    prompt_len: int
    max_new_tokens: int
    arrival_step: int = 0
    generated: int = 0
    block_table: list[int] = field(default_factory=list)
    admitted_step: int | None = None
    finished_step: int | None = None
    stalled_steps: int = 0

    @property
    def live_tokens(self) -> int:
        return self.prompt_len + self.generated

    @property
    def finished(self) -> bool:
        return self.finished_step is not None


@dataclass
class CacheStats:
    capacity_blocks: int
    used_blocks: int
    block_size: int
    live_tokens: int
    active_sequences: int

    @property
    def allocated_slots(self) -> int:
        return self.used_blocks * self.block_size

    @property
    def utilization(self) -> float:
        return self.live_tokens / self.allocated_slots if self.allocated_slots else 0.0

    @property
    def block_utilization(self) -> float:
        return self.used_blocks / self.capacity_blocks if self.capacity_blocks else 0.0

    @property
    def internal_waste(self) -> int:
        return self.allocated_slots - self.live_tokens


@dataclass
class Snapshot:
    step: int
    active: list[str]
    waiting: list[str]
    admitted: list[str]
    completed: list[str]
    used_blocks: int
    capacity_blocks: int
    live_tokens: int
    allocated_slots: int
    utilization: float
    block_utilization: float
    stall_events: int


class PagedKVCache:
    def __init__(self, capacity_blocks: int, block_size: int = 16):
        if capacity_blocks <= 0 or block_size <= 0:
            raise ValueError("capacity_blocks and block_size must be positive")
        self.capacity_blocks = capacity_blocks
        self.block_size = block_size
        self.free_blocks: deque[int] = deque(range(capacity_blocks))
        self.block_tables: dict[str, list[int]] = {}
        self.sequences: dict[str, Sequence] = {}

    @property
    def used_blocks(self) -> int:
        return self.capacity_blocks - len(self.free_blocks)

    def _blocks_needed(self, tokens: int) -> int:
        return (tokens + self.block_size - 1) // self.block_size

    def admit(self, sequence: Sequence, step: int | None = None) -> bool:
        needed = self._blocks_needed(sequence.prompt_len)
        if needed > len(self.free_blocks):
            return False
        blocks = [self.free_blocks.popleft() for _ in range(needed)]
        sequence.block_table = blocks
        sequence.admitted_step = step
        self.block_tables[sequence.seq_id] = blocks
        self.sequences[sequence.seq_id] = sequence
        return True

    def append_token(self, seq_id: str) -> bool:
        sequence = self.sequences[seq_id]
        sequence.generated += 1
        needed = self._blocks_needed(sequence.live_tokens)
        current = len(sequence.block_table)
        if needed > current:
            if not self.free_blocks:
                sequence.generated -= 1
                sequence.stalled_steps += 1
                return False
            sequence.block_table.append(self.free_blocks.popleft())
        return True

    def free(self, seq_id: str, step: int | None = None) -> None:
        sequence = self.sequences.get(seq_id)
        if sequence is None:
            return
        for block in sequence.block_table:
            self.free_blocks.append(block)
        sequence.block_table = []
        sequence.finished_step = step
        self.block_tables.pop(seq_id, None)

    def stats(self) -> CacheStats:
        active_sequences = [
            sequence for sequence in self.sequences.values() if not sequence.finished
        ]
        live = sum(sequence.live_tokens for sequence in active_sequences)
        active = len(active_sequences)
        return CacheStats(
            capacity_blocks=self.capacity_blocks,
            used_blocks=self.used_blocks,
            block_size=self.block_size,
            live_tokens=live,
            active_sequences=active,
        )


def simulate(
    requests: list[Sequence],
    *,
    capacity_blocks: int = 32,
    block_size: int = 16,
    max_steps: int = 200,
) -> tuple[list[Snapshot], dict[str, Sequence], PagedKVCache]:
    """Run a deterministic continuous-batching simulation.

    Each step:
      1. admit waiting requests whose prompt fits;
      2. let every active request append one token (if a block is available);
      3. complete requests that reached max_new_tokens and free their blocks.
    """
    cache = PagedKVCache(capacity_blocks, block_size)
    pending = list(requests)
    active: list[Sequence] = []
    completed: list[str] = []
    snapshots: list[Snapshot] = []
    stalled_events = 0

    for step in range(max_steps):
        admitted_this_step: list[str] = []
        completed_this_step: list[str] = []

        # Admit in arrival order.
        while pending and pending[0].arrival_step <= step:
            candidate = pending[0]
            if cache.admit(candidate, step):
                pending.pop(0)
                active.append(candidate)
                admitted_this_step.append(candidate.seq_id)
            else:
                break

        # Decode one token for every active sequence.
        for sequence in list(active):
            if sequence.finished:
                continue
            if not cache.append_token(sequence.seq_id):
                stalled_events += 1
            if sequence.generated >= sequence.max_new_tokens:
                cache.free(sequence.seq_id, step)
                active.remove(sequence)
                completed.append(sequence.seq_id)
                completed_this_step.append(sequence.seq_id)

        stats = cache.stats()
        snapshots.append(
            Snapshot(
                step=step,
                active=[sequence.seq_id for sequence in active],
                waiting=[sequence.seq_id for sequence in pending],
                admitted=admitted_this_step,
                completed=completed_this_step,
                used_blocks=stats.used_blocks,
                capacity_blocks=capacity_blocks,
                live_tokens=stats.live_tokens,
                allocated_slots=stats.allocated_slots,
                utilization=stats.utilization,
                block_utilization=stats.block_utilization,
                stall_events=stalled_events,
            )
        )

        if not pending and not active:
            break

    return snapshots, cache.sequences, cache


def demo_requests() -> list[Sequence]:
    return [
        Sequence("A", prompt_len=48, max_new_tokens=40, arrival_step=0),
        Sequence("B", prompt_len=120, max_new_tokens=32, arrival_step=0),
        Sequence("C", prompt_len=80, max_new_tokens=24, arrival_step=1),
        Sequence("D", prompt_len=200, max_new_tokens=16, arrival_step=3),
    ]


def summarize_demo(snapshots: list[Snapshot], sequences: dict[str, Sequence]) -> str:
    if not snapshots:
        return "no simulation steps"
    peak_used = max(snapshot.used_blocks for snapshot in snapshots)
    peak_live = max(snapshot.live_tokens for snapshot in snapshots)
    peak_alloc_snapshot = max(snapshots, key=lambda snapshot: snapshot.allocated_slots)
    waste = peak_alloc_snapshot.allocated_slots - peak_alloc_snapshot.live_tokens
    lines = [
        f"steps simulated: {len(snapshots)}",
        (
            f"peak used blocks: {peak_used}/{snapshots[0].capacity_blocks} "
            f"({peak_used / snapshots[0].capacity_blocks * 100:.0f}%)"
        ),
        f"peak live tokens: {peak_live}",
        (
            f"peak allocated slots: {peak_alloc_snapshot.allocated_slots} "
            f"(internal waste at that step: {waste})"
        ),
    ]
    for sequence in sequences.values():
        wait = (
            (sequence.admitted_step - sequence.arrival_step)
            if sequence.admitted_step is not None
            else None
        )
        lines.append(
            f"{sequence.seq_id}: admitted step {sequence.admitted_step}, "
            f"finished step {sequence.finished_step}, wait {wait}, "
            f"stalled {sequence.stalled_steps}"
        )
    return "\n".join(lines)


def memory_comparison(
    *,
    kv_bytes_per_token: float,
    context: int,
    concurrent_sequences: int,
    paged_tokens_per_sequence: int,
    block_size: int = 16,
) -> dict[str, float]:
    """Compare naive full-context reservation with paged allocation."""
    naive = kv_bytes_per_token * context * concurrent_sequences
    paged_tokens = paged_tokens_per_sequence * concurrent_sequences
    blocks = (paged_tokens + block_size - 1) // block_size
    paged = kv_bytes_per_token * blocks * block_size
    return {
        "naive_bytes": naive,
        "paged_bytes": paged,
        "saving_factor": naive / paged if paged else 0.0,
        "paged_tokens": paged_tokens,
        "paged_blocks": blocks,
    }


def find_sequence(sequences: list[Sequence], seq_id: str) -> Sequence | None:
    for sequence in sequences:
        if sequence.seq_id == seq_id:
            return sequence
    return None
