"""Project paths, model registry, and server settings.

Everything the lab needs to find lives here. Keeping paths and defaults in one
module makes the rest of the code easy to read.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

# src/inference_lab/config.py -> project root
ROOT = Path(__file__).resolve().parents[2]

VENDOR_DIR = Path(os.environ.get("ILAB_VENDOR_DIR", ROOT / "vendor"))
LLAMA_DIR = VENDOR_DIR / "llama.cpp"
MODELS_DIR = Path(os.environ.get("ILAB_MODELS_DIR", ROOT / "models"))
DATA_DIR = Path(os.environ.get("ILAB_DATA_DIR", ROOT / "data"))
BENCH_DIR = DATA_DIR / "benchmarks"
LOG_DIR = DATA_DIR / "logs"

for _directory in (VENDOR_DIR, MODELS_DIR, BENCH_DIR, LOG_DIR):
    _directory.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# llama.cpp release
# ---------------------------------------------------------------------------

# llama.cpp uses nightly build tags. This is the build this lab was tested with.
LLAMA_TAG = os.environ.get("ILAB_LLAMA_TAG", "b12050")
LLAMA_RELEASE_BASE = "https://github.com/ggml-org/llama.cpp/releases/download"


def llama_asset_name(tag: str = LLAMA_TAG) -> str:
    """Return the right prebuilt release asset for this machine."""
    import platform

    system = platform.system()
    machine = platform.machine().lower()

    if system == "Windows":
        arch = "arm64" if machine in {"arm64", "aarch64"} else "x64"
        return f"llama-{tag}-bin-win-cpu-{arch}.zip"
    if system == "Darwin":
        arch = "arm64" if machine in {"arm64", "aarch64"} else "x64"
        return f"llama-{tag}-bin-macos-{arch}.tar.gz"
    # Linux
    arch = "arm64" if machine in {"arm64", "aarch64"} else "x64"
    return f"llama-{tag}-bin-ubuntu-{arch}.tar.gz"


def find_llama_server() -> Path | None:
    """Locate llama-server, allowing an override via ILAB_LLAMA_SERVER."""
    override = os.environ.get("ILAB_LLAMA_SERVER")
    if override:
        path = Path(override)
        return path if path.exists() else None

    exe = "llama-server.exe" if os.name == "nt" else "llama-server"
    candidates = [LLAMA_DIR / exe, LLAMA_DIR / "bin" / exe]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    on_path = shutil.which("llama-server")
    return Path(on_path) if on_path else None


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    repo: str
    filename: str
    size_mb: int
    notes: str = ""


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "lfm3-1.7b-q4": ModelSpec(
        key="lfm3-1.7b-q4",
        label="LFM3 1.7B Q4_K_M",
        repo="LiquidAI/LFM3-1.7B-GGUF",
        filename="LFM3-1.7B-Q4_K_M.gguf",
        size_mb=1049,
        notes="default; best 8 GB balance",
    ),
    "lfm3-1.7b-qad": ModelSpec(
        key="lfm3-1.7b-qad",
        label="LFM3 1.7B QAD Q4_0",
        repo="LiquidAI/LFM3-1.7B-GGUF",
        filename="LFM3-1.7B-QAD-Q4_0.gguf",
        size_mb=1001,
        notes="quant-aware distillation",
    ),
    "lfm3-1.7b-q8": ModelSpec(
        key="lfm3-1.7b-q8",
        label="LFM3 1.7B Q8_0",
        repo="LiquidAI/LFM3-1.7B-GGUF",
        filename="LFM3-1.7B-Q8_0.gguf",
        size_mb=1761,
        notes="near-lossless reference",
    ),
    "lfm2.5-1.2b-q4": ModelSpec(
        key="lfm2.5-1.2b-q4",
        label="LFM2.5 1.2B Q4_K_M",
        repo="LiquidAI/LFM2.5-1.2B-Instruct-GGUF",
        filename="LFM2.5-1.2B-Instruct-Q4_K_M.gguf",
        size_mb=697,
        notes="older, smaller generation",
    ),
    "lfm2.5-350m-q4": ModelSpec(
        key="lfm2.5-350m-q4",
        label="LFM2.5 350M Q4_K_M",
        repo="LiquidAI/LFM2.5-350M-GGUF",
        filename="LFM2.5-350M-Q4_K_M.gguf",
        size_mb=219,
        notes="tiny; fast experiments",
    ),
}

DEFAULT_MODEL_KEY = "lfm3-1.7b-q4"


def get_model_spec(key: str) -> ModelSpec:
    try:
        return MODEL_REGISTRY[key]
    except KeyError as exc:
        known = ", ".join(sorted(MODEL_REGISTRY))
        raise KeyError(f"Unknown model key {key!r}. Known keys: {known}") from exc


def resolve_model(value: str | None = None) -> Path:
    """Resolve a model key, filename, or path to an existing GGUF file."""
    value = value or os.environ.get("ILAB_MODEL") or DEFAULT_MODEL_KEY

    path = Path(value).expanduser()
    if path.exists():
        return path.resolve()

    spec = MODEL_REGISTRY.get(value)
    if spec is not None:
        candidate = MODELS_DIR / spec.filename
        if candidate.exists():
            return candidate
        raise FileNotFoundError(
            f"Model {spec.key!r} is not downloaded yet.\n"
            f"Run: ilab download {spec.key}\n"
            f"Expected: {candidate}"
        )

    candidate = MODELS_DIR / value
    if candidate.exists():
        return candidate

    # Last chance: any .gguf in models/ whose name starts with the value.
    matches = sorted(MODELS_DIR.glob(f"*{value}*.gguf"))
    if len(matches) == 1:
        return matches[0]

    raise FileNotFoundError(
        f"Could not resolve model {value!r}. Put a .gguf file in {MODELS_DIR} "
        f"or choose one of: {', '.join(sorted(MODEL_REGISTRY))}"
    )


def installed_models() -> list[ModelSpec]:
    return [spec for spec in MODEL_REGISTRY.values() if (MODELS_DIR / spec.filename).exists()]


# ---------------------------------------------------------------------------
# Server settings
# ---------------------------------------------------------------------------


@dataclass
class ServerConfig:
    model: Path
    host: str = "127.0.0.1"
    port: int = 8080
    ctx: int = 8192
    threads: int = 4
    threads_batch: int | None = None
    parallel: int = 1
    batch: int = 2048
    ubatch: int = 512
    flash_attn: str = "auto"
    reasoning: str = "auto"  # on / off / auto
    reasoning_format: str = "auto"
    cache_type_k: str = "f16"
    cache_type_v: str = "f16"
    jinja: bool = True
    metrics: bool = True
    webui: bool = False
    alias: str = "lfm3"
    log_file: Path | None = None
    extra_args: tuple[str, ...] = field(default_factory=tuple)

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def to_args(self) -> list[str]:
        args = [
            "--model",
            str(self.model),
            "--host",
            self.host,
            "--port",
            str(self.port),
            "--ctx-size",
            str(self.ctx),
            "--threads",
            str(self.threads),
            "--parallel",
            str(self.parallel),
            "--batch-size",
            str(self.batch),
            "--ubatch-size",
            str(self.ubatch),
            "--flash-attn",
            self.flash_attn,
            "--cache-type-k",
            self.cache_type_k,
            "--cache-type-v",
            self.cache_type_v,
            "--reasoning",
            self.reasoning,
            "--reasoning-format",
            self.reasoning_format,
            "--alias",
            self.alias,
        ]
        if self.threads_batch is not None:
            args += ["--threads-batch", str(self.threads_batch)]
        if self.jinja:
            args.append("--jinja")
        if self.metrics:
            args.append("--metrics")
        if not self.webui:
            args.append("--no-webui")
        if self.log_file is not None:
            args += ["--log-file", str(self.log_file)]
        args += list(self.extra_args)
        return args


def default_server_config(model: Path, **overrides) -> ServerConfig:
    values = {
        "model": model,
        "ctx": int(os.environ.get("ILAB_CTX", "8192")),
        "threads": int(os.environ.get("ILAB_THREADS", "4")),
        "port": int(os.environ.get("ILAB_PORT", "8080")),
    }
    values.update(overrides)
    return ServerConfig(**values)
