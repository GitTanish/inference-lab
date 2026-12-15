"""Downloads for llama.cpp binaries and GGUF models.

Two lessons live here:
1. A release build is just a zip of native libraries plus a small executable.
2. A GGUF model is a single file served over HTTP; resume support matters.
"""

from __future__ import annotations

import platform
import shutil
import tarfile
import time
import zipfile
from pathlib import Path

import httpx
from rich.console import Console
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    TextColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)

from .config import (
    LLAMA_DIR,
    LLAMA_RELEASE_BASE,
    LLAMA_TAG,
    MODELS_DIR,
    ModelSpec,
    llama_asset_name,
)

console = Console()


def download_file(
    url: str,
    destination: Path,
    *,
    label: str | None = None,
    force: bool = False,
    timeout: float = 60.0,
) -> Path:
    """Download with resume support and a progress bar."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    label = label or destination.name

    with httpx.Client(follow_redirects=True, timeout=timeout) as client:
        head = client.head(url)
        head.raise_for_status()
        total = int(head.headers.get("content-length", 0) or 0)
        accept_ranges = head.headers.get("accept-ranges", "").lower() == "bytes"

    existing = destination.stat().st_size if destination.exists() else 0
    if force and destination.exists():
        destination.unlink()
        existing = 0
    if total and existing == total:
        console.print(f"[green]Already downloaded[/] {label} ({total / 1024**2:.1f} MiB)")
        return destination
    if total and existing > total:
        destination.unlink()
        existing = 0

    mode = "ab" if existing and accept_ranges else "wb"
    headers = {"Range": f"bytes={existing}-"} if mode == "ab" else {}
    downloaded = existing

    with Progress(
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        DownloadColumn(),
        TransferSpeedColumn(),
        TimeRemainingColumn(),
        console=console,
    ) as progress:
        task = progress.add_task(label, total=total or None, completed=downloaded)

        for attempt in range(1, 4):
            try:
                with httpx.Client(follow_redirects=True, timeout=None) as client, client.stream(
                    "GET", url, headers=headers
                ) as response:
                    if response.status_code == 416 and total and downloaded == total:
                        break
                    response.raise_for_status()
                    if mode == "ab" and response.status_code == 200:
                        # Server ignored Range: restart from zero.
                        mode = "wb"
                        downloaded = 0
                        progress.update(task, completed=0)

                    with destination.open(mode) as handle:
                        for chunk in response.iter_bytes(chunk_size=1024 * 512):
                            handle.write(chunk)
                            downloaded += len(chunk)
                            progress.update(task, completed=downloaded)
                break
            except (httpx.HTTPError, OSError) as exc:
                if attempt == 3:
                    raise
                console.print(f"[yellow]Retry {attempt}/3 after:[/] {exc}")
                time.sleep(2)
                headers = {"Range": f"bytes={downloaded}-"}
                mode = "ab"

    final_size = destination.stat().st_size
    if total and final_size != total:
        raise RuntimeError(f"Download incomplete: {final_size} of {total} bytes ({label})")
    return destination


def download_llama_cpp(tag: str = LLAMA_TAG, *, force: bool = False) -> Path:
    """Download and extract a prebuilt llama.cpp release."""
    from .config import find_llama_server

    server = find_llama_server()
    if server and not force:
        console.print(f"[green]llama.cpp already installed:[/] {server.parent}")
        return server.parent

    asset = llama_asset_name(tag)
    url = f"{LLAMA_RELEASE_BASE}/{tag}/{asset}"
    archive = LLAMA_DIR.parent / asset

    console.print(f"Downloading [bold]{asset}[/] ...")
    download_file(url, archive, label=asset, force=force)

    if LLAMA_DIR.exists() and force:
        shutil.rmtree(LLAMA_DIR)
    LLAMA_DIR.mkdir(parents=True, exist_ok=True)

    console.print(f"Extracting to [bold]{LLAMA_DIR}[/] ...")
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(LLAMA_DIR)
    else:
        with tarfile.open(archive, "r:gz") as tf:
            tf.extractall(LLAMA_DIR)
        # Some archives contain a single top-level directory.
        entries = list(LLAMA_DIR.iterdir())
        if len(entries) == 1 and entries[0].is_dir():
            inner = entries[0]
            for child in inner.iterdir():
                shutil.move(str(child), LLAMA_DIR / child.name)
            inner.rmdir()

    (LLAMA_DIR / ".version").write_text(tag + "\n", encoding="utf-8")

    server = find_llama_server()
    if server is None:
        raise RuntimeError(
            f"Extracted {asset} but llama-server was not found in {LLAMA_DIR}. "
            "Check the release asset for your platform."
        )
    console.print(f"[green]llama.cpp ready:[/] {server}")
    return server.parent


def download_model(spec: ModelSpec, *, force: bool = False) -> Path:
    """Download one GGUF model from Hugging Face."""
    destination = MODELS_DIR / spec.filename
    if destination.exists() and not force:
        size = destination.stat().st_size / 1024**2
        console.print(f"[green]Model already present:[/] {destination} ({size:.1f} MiB)")
        return destination

    url = f"https://huggingface.co/{spec.repo}/resolve/main/{spec.filename}"
    console.print(f"Downloading [bold]{spec.label}[/] (~{spec.size_mb} MiB)...")
    download_file(url, destination, label=spec.filename, force=force)

    # A quick sanity check: every GGUF starts with the ASCII magic "GGUF".
    with destination.open("rb") as handle:
        magic = handle.read(4)
    if magic != b"GGUF":
        raise RuntimeError(f"Downloaded file is not a GGUF: {destination}")
    console.print(f"[green]Model ready:[/] {destination}")
    return destination


def describe_platform() -> str:
    return f"{platform.system()} {platform.release()} ({platform.machine()}), Python {platform.python_version()}"
