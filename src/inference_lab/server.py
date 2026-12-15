"""Start, stop, and observe a llama.cpp server process.

The server is the boundary between "a model file" and "an inference service".
It loads weights, allocates the KV cache, exposes an HTTP API, and keeps the
model warm between requests. This module makes that lifecycle explicit.
"""

from __future__ import annotations

import os
import socket
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Self

import httpx
import psutil

from .config import LOG_DIR, ServerConfig, find_llama_server


def find_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


class ServerError(RuntimeError):
    pass


class LlamaServer:
    """Context manager around llama-server.

    Example:
        with LlamaServer(config) as server:
            print(server.base_url)
    """

    def __init__(self, config: ServerConfig, *, startup_timeout: float = 180.0):
        self.config = config
        self.startup_timeout = startup_timeout
        self.process: subprocess.Popen | None = None
        self.log_path = config.log_file
        self._log_handle = None

        if self.config.port == 0:
            self.config.port = find_free_port(self.config.host)

    @property
    def base_url(self) -> str:
        return self.config.base_url

    @property
    def pid(self) -> int | None:
        return self.process.pid if self.process else None

    def executable(self) -> Path:
        server = find_llama_server()
        if server is None:
            raise ServerError(
                "llama-server was not found. Run `ilab setup` to download a "
                "prebuilt llama.cpp release, or set ILAB_LLAMA_SERVER."
            )
        return server

    def start(self) -> LlamaServer:
        if self.process is not None and self.process.poll() is None:
            return self

        executable = self.executable()
        if self.log_path is None:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            self.log_path = LOG_DIR / f"server-{stamp}-{self.config.port}.log"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_handle = self.log_path.open("w", encoding="utf-8", errors="replace")

        command = [str(executable), *self.config.to_args()]
        creationflags = 0
        if os.name == "nt":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

        self.process = subprocess.Popen(
            command,
            cwd=str(executable.parent),
            stdout=self._log_handle,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            creationflags=creationflags,
        )

        try:
            self._wait_until_ready()
        except Exception:
            self.stop()
            raise
        return self

    def _wait_until_ready(self) -> None:
        deadline = time.monotonic() + self.startup_timeout
        url = f"{self.base_url}/health"
        last_error: Exception | None = None

        while time.monotonic() < deadline:
            if self.process and self.process.poll() is not None:
                raise ServerError(
                    f"llama-server exited with code {self.process.returncode}.\n"
                    f"Log: {self.log_path}\n{self.logs_tail()}"
                )
            try:
                response = httpx.get(url, timeout=2.0)
                if response.status_code == 200:
                    return
            except httpx.HTTPError as exc:  # connection refused while loading
                last_error = exc
            time.sleep(0.5)

        raise ServerError(
            f"llama-server did not become healthy within {self.startup_timeout:.0f}s "
            f"({last_error}).\nLog: {self.log_path}\n{self.logs_tail()}"
        )

    def stop(self) -> None:
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=5)
            self.process = None
        if self._log_handle is not None:
            self._log_handle.close()
            self._log_handle = None

    def logs_tail(self, lines: int = 60) -> str:
        if not self.log_path or not self.log_path.exists():
            return ""
        text = self.log_path.read_text(encoding="utf-8", errors="replace")
        return "\n".join(text.splitlines()[-lines:])

    def rss_mb(self) -> float | None:
        if self.process is None or self.process.poll() is not None:
            return None
        try:
            return psutil.Process(self.process.pid).memory_info().rss / 1024**2
        except psutil.Error:
            return None

    def wait_until_stopped(self) -> None:
        """Block until the server exits (used by `ilab serve`)."""
        if self.process is None:
            raise ServerError("Server is not running")
        try:
            self.process.wait()
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def __enter__(self) -> Self:
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()


def is_healthy(base_url: str, timeout: float = 2.0) -> bool:
    try:
        response = httpx.get(f"{base_url.rstrip('/')}/health", timeout=timeout)
        return response.status_code == 200
    except httpx.HTTPError:
        return False
