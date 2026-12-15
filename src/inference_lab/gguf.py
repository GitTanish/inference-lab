"""A small, readable GGUF reader.

GGUF is the file format used by llama.cpp. Reading it is a great first lesson:
a model file is just a header, a JSON-like metadata dictionary, a tensor
directory, and a blob of tensor data.

Format reference: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
"""

from __future__ import annotations

import struct
from collections import Counter
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any

GGUF_MAGIC = 0x46554747  # "GGUF" in little-endian


class GGUFValueType(IntEnum):
    UINT8 = 0
    INT8 = 1
    UINT16 = 2
    INT16 = 3
    UINT32 = 4
    INT32 = 5
    FLOAT32 = 6
    BOOL = 7
    STRING = 8
    ARRAY = 9
    UINT64 = 10
    INT64 = 11
    FLOAT64 = 12


# ggml_type enum plus the block layout needed to compute tensor sizes.
# (elements per block, bytes per block)
GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
}

# Aliases used by some GGUF writers
GGML_TYPES[31] = ("Q4_0_4_4", 32, 18)
GGML_TYPES[32] = ("Q4_0_4_8", 32, 18)
GGML_TYPES[33] = ("Q4_0_8_8", 32, 18)
GGML_TYPES[34] = ("TQ1_0", 256, 54)
GGML_TYPES[35] = ("TQ2_0", 256, 66)
GGML_TYPES[39] = ("MXFP4", 32, 17)


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


@dataclass
class TensorInfo:
    name: str
    shape: tuple[int, ...]
    ggml_type: int
    offset: int
    n_elements: int = 0
    n_bytes: int = 0

    @property
    def type_name(self) -> str:
        return GGML_TYPES.get(self.ggml_type, (f"UNKNOWN_{self.ggml_type}", 0, 0))[0]

    @property
    def bits_per_weight(self) -> float:
        return self.n_bytes * 8 / self.n_elements if self.n_elements else 0.0

    @property
    def layer_index(self) -> int | None:
        # blk.12.attn_k.weight -> 12
        parts = self.name.split(".")
        if len(parts) > 1 and parts[0] == "blk" and parts[1].isdigit():
            return int(parts[1])
        return None


@dataclass
class GGUFFile:
    path: Path
    version: int
    tensor_count: int
    metadata: dict[str, Any]
    tensors: list[TensorInfo]
    data_offset: int
    alignment: int
    file_size: int

    # -- convenience ------------------------------------------------------

    def get(self, key: str, default: Any = None) -> Any:
        return self.metadata.get(key, default)

    @property
    def architecture(self) -> str:
        return str(self.get("general.architecture", "unknown"))

    def arch(self, key: str, default: Any = None) -> Any:
        """Read an architecture-specific key, e.g. arch('context_length')."""
        return self.get(f"{self.architecture}.{key}", default)

    @property
    def parameter_count(self) -> int:
        return sum(t.n_elements for t in self.tensors)

    @property
    def tensor_bytes(self) -> int:
        return sum(t.n_bytes for t in self.tensors)

    @property
    def bits_per_weight(self) -> float:
        return self.tensor_bytes * 8 / self.parameter_count if self.parameter_count else 0.0

    def type_breakdown(self) -> list[tuple[str, int, int, int]]:
        """Return (type, tensors, parameters, bytes), largest first."""
        params: Counter[str] = Counter()
        counts: Counter[str] = Counter()
        sizes: Counter[str] = Counter()
        for tensor in self.tensors:
            params[tensor.type_name] += tensor.n_elements
            counts[tensor.type_name] += 1
            sizes[tensor.type_name] += tensor.n_bytes
        rows = [(name, counts[name], params[name], sizes[name]) for name in params]
        return sorted(rows, key=lambda row: row[3], reverse=True)

    def attention_layers(self) -> list[int]:
        """Layer indices that actually contain K/V tensors.

        LFM3 is hybrid: many layers are convolutions and have no KV cache at
        all. Inspecting tensor names is a reliable way to find the attention
        layers without hard-coding the architecture.
        """
        layers: set[int] = set()
        for tensor in self.tensors:
            if ".attn_k" in tensor.name or ".attn_v" in tensor.name:
                index = tensor.layer_index
                if index is not None:
                    layers.add(index)
        return sorted(layers)

    def kv_cache_bytes(
        self,
        ctx: int,
        kv_dtype: str = "f16",
        sliding_layers: int | None = None,
    ) -> dict[str, Any]:
        """Estimate KV-cache memory from the model's per-layer metadata.

        LFM3 is a hybrid. `attention.head_count_kv` is an array with 0 for
        convolution layers, and `attention.sliding_window_pattern` says which
        attention layers only keep the recent 256 tokens. That makes the
        estimate much smaller than a naive "all layers keep full context".
        """
        block_count = int(self.arch("block_count", 0) or 0)
        head_count = int(self.arch("attention.head_count", 0) or 0)
        head_dim = self.arch("attention.key_length")
        if not head_dim and head_count:
            head_dim = int(self.arch("embedding_length", 0) or 0) // head_count
        head_dim = int(head_dim or 0)

        bytes_per_element = {
            "f16": 2.0,
            "bf16": 2.0,
            "f32": 4.0,
            "q8_0": 34 / 32,
            "q4_0": 18 / 32,
        }.get(kv_dtype, 2.0)

        kv_heads_raw = self.arch("attention.head_count_kv", head_count)
        if isinstance(kv_heads_raw, list):
            kv_heads = [int(value or 0) for value in kv_heads_raw]
        else:
            # A scalar means every layer is an attention layer.
            kv_heads = [int(kv_heads_raw or 0)] * block_count

        sliding_window = int(self.arch("attention.sliding_window", 0) or 0)
        pattern = self.arch("attention.sliding_window_pattern")
        if not isinstance(pattern, list):
            pattern = []
        if sliding_layers is not None:
            # Optional override: last N attention layers slide.
            attention_indices = [i for i, value in enumerate(kv_heads) if value > 0]
            chosen = set(attention_indices[-int(sliding_layers):])
            pattern = [i in chosen for i in range(len(kv_heads))]

        total_bytes = 0
        full_bytes = 0
        # K and V, each with head_dim values per KV head.
        elements_per_token_per_head = 2 * head_dim
        attention_layers = 0
        global_layers = 0
        sliding_layers_count = 0

        for layer, heads in enumerate(kv_heads):
            if heads <= 0:
                continue
            attention_layers += 1
            is_sliding = bool(pattern[layer]) if layer < len(pattern) else False
            if is_sliding:
                sliding_layers_count += 1
                tokens = min(ctx, sliding_window) if sliding_window else ctx
            else:
                global_layers += 1
                tokens = ctx
            layer_token_bytes = elements_per_token_per_head * heads * bytes_per_element
            total_bytes += int(layer_token_bytes * tokens)
            full_bytes += int(layer_token_bytes * ctx)

        if attention_layers == 0:
            # Embedding-only model or unusual metadata: fall back to block count.
            attention_layers = block_count
            per_layer = elements_per_token_per_head * head_count * bytes_per_element
            total_bytes = full_bytes = int(per_layer * ctx * block_count)

        return {
            "attention_layers": attention_layers,
            "sliding_layers": sliding_layers_count,
            "global_layers": global_layers,
            "sliding_window": sliding_window,
            "head_count": head_count,
            "head_dim": head_dim,
            "kv_dtype": kv_dtype,
            "bytes_per_token_all_layers": (total_bytes / ctx) if ctx else 0,
            "full_ctx_bytes": full_bytes,
            "effective_ctx_bytes": total_bytes,
        }


class _Reader:
    def __init__(self, f):
        self.f = f

    def read(self, n: int) -> bytes:
        data = self.f.read(n)
        if len(data) != n:
            raise ValueError(f"Unexpected end of GGUF file (wanted {n} bytes)")
        return data

    def u8(self) -> int:
        return struct.unpack("<B", self.read(1))[0]

    def i8(self) -> int:
        return struct.unpack("<b", self.read(1))[0]

    def u16(self) -> int:
        return struct.unpack("<H", self.read(2))[0]

    def i16(self) -> int:
        return struct.unpack("<h", self.read(2))[0]

    def u32(self) -> int:
        return struct.unpack("<I", self.read(4))[0]

    def i32(self) -> int:
        return struct.unpack("<i", self.read(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.read(8))[0]

    def i64(self) -> int:
        return struct.unpack("<q", self.read(8))[0]

    def f32(self) -> float:
        return struct.unpack("<f", self.read(4))[0]

    def f64(self) -> float:
        return struct.unpack("<d", self.read(8))[0]

    def string(self) -> str:
        length = self.u64()
        return self.read(length).decode("utf-8", errors="replace")

    def value(self, value_type: int) -> Any:
        if value_type == GGUFValueType.UINT8:
            return self.u8()
        if value_type == GGUFValueType.INT8:
            return self.i8()
        if value_type == GGUFValueType.UINT16:
            return self.u16()
        if value_type == GGUFValueType.INT16:
            return self.i16()
        if value_type == GGUFValueType.UINT32:
            return self.u32()
        if value_type == GGUFValueType.INT32:
            return self.i32()
        if value_type == GGUFValueType.FLOAT32:
            return self.f32()
        if value_type == GGUFValueType.BOOL:
            return bool(self.u8())
        if value_type == GGUFValueType.STRING:
            return self.string()
        if value_type == GGUFValueType.ARRAY:
            item_type = self.u32()
            length = self.u64()
            return [self.value(item_type) for _ in range(length)]
        if value_type == GGUFValueType.UINT64:
            return self.u64()
        if value_type == GGUFValueType.INT64:
            return self.i64()
        if value_type == GGUFValueType.FLOAT64:
            return self.f64()
        raise ValueError(f"Unknown GGUF value type: {value_type}")


def read_gguf(path: str | Path) -> GGUFFile:
    path = Path(path)
    with path.open("rb") as f:
        reader = _Reader(f)

        magic = reader.u32()
        if magic != GGUF_MAGIC:
            raise ValueError(f"{path} is not a GGUF file (magic=0x{magic:08x})")

        version = reader.u32()
        tensor_count = reader.u64()
        metadata_count = reader.u64()

        metadata: dict[str, Any] = {}
        for _ in range(metadata_count):
            key = reader.string()
            value_type = reader.u32()
            metadata[key] = reader.value(value_type)

        tensors: list[TensorInfo] = []
        for _ in range(tensor_count):
            name = reader.string()
            n_dims = reader.u32()
            shape = tuple(reader.u64() for _ in range(n_dims))
            ggml_type = reader.u32()
            offset = reader.u64()

            n_elements = 1
            for dimension in shape:
                n_elements *= dimension

            _, block_size, type_size = GGML_TYPES.get(ggml_type, ("?", 1, 0))
            if block_size and n_elements % block_size == 0:
                n_bytes = (n_elements // block_size) * type_size
            elif block_size:
                # A malformed or unrecognised type: round up rather than crash.
                n_bytes = ((n_elements + block_size - 1) // block_size) * type_size
            else:
                n_bytes = 0

            tensors.append(
                TensorInfo(
                    name=name,
                    shape=shape,
                    ggml_type=ggml_type,
                    offset=offset,
                    n_elements=n_elements,
                    n_bytes=n_bytes,
                )
            )

        alignment = int(metadata.get("general.alignment", 32) or 32)
        data_offset = _align_up(f.tell(), alignment)
        file_size = path.stat().st_size

    return GGUFFile(
        path=path,
        version=version,
        tensor_count=tensor_count,
        metadata=metadata,
        tensors=tensors,
        data_offset=data_offset,
        alignment=alignment,
        file_size=file_size,
    )


def format_bytes(value: float) -> str:
    """Human-readable bytes using binary units."""
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(value) < 1024 or unit == "TiB":
            return f"{value:.2f} {unit}" if unit != "B" else f"{value:.0f} B"
        value /= 1024
    return f"{value:.2f} TiB"


def format_count(value: int) -> str:
    if value >= 1_000_000_000:
        return f"{value / 1_000_000_000:.2f}B"
    if value >= 1_000_000:
        return f"{value / 1_000_000:.1f}M"
    if value >= 1_000:
        return f"{value / 1_000:.1f}K"
    return str(value)


def default_ctx(gguf: GGUFFile, limit: int = 8192) -> int:
    trained = int(gguf.arch("context_length", limit) or limit)
    return min(trained, limit)


def metadata_preview(gguf: GGUFFile, limit: int = 40) -> list[tuple[str, str]]:
    """Interesting metadata first, without dumping the tokenizer vocabulary."""
    rows: list[tuple[str, str]] = []
    preferred_prefixes = ("general.", f"{gguf.architecture}.", "tokenizer.")
    keys = [
        key
        for key in gguf.metadata
        if any(key.startswith(prefix) for prefix in preferred_prefixes)
        and key != "tokenizer.ggml.tokens"
    ]
    for key in sorted(keys)[:limit]:
        value = gguf.metadata[key]
        if isinstance(value, list):
            preview = f"[{len(value)} items]"
            if value and len(value) <= 8:
                preview += " " + repr(value)
        elif isinstance(value, str) and len(value) > 80:
            preview = value[:77] + "..."
        else:
            preview = str(value)
        rows.append((key, preview))
    return rows
