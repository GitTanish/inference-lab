"""HTTP client for llama.cpp's OpenAI-compatible server.

This is deliberately thin: you can read every request it makes. The goal is to
show that "talking to a local model" is just HTTP + server-sent events.

Endpoints used:
  GET  /health        readiness
  GET  /props         model + context info
  POST /tokenize      text -> token ids
  POST /detokenize    token ids -> text
  POST /v1/chat/completions
  POST /completion    raw completion with timings and top probabilities
  GET  /metrics       Prometheus metrics (when --metrics is enabled)
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Self

import httpx

from .metrics import GenerationStats, stats_from_timings


class InferenceError(RuntimeError):
    def __init__(self, message: str, *, status_code: int | None = None, body: str = ""):
        super().__init__(message)
        self.status_code = status_code
        self.body = body


@dataclass
class StreamEvent:
    text: str = ""
    reasoning: str = ""
    finished: bool = False
    stats: GenerationStats | None = None


@dataclass
class ChatResult:
    text: str
    reasoning: str = ""
    stats: GenerationStats | None = None
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass
class CompletionResult:
    text: str
    tokens: list[int] = field(default_factory=list)
    stats: GenerationStats | None = None
    probabilities: list[dict[str, Any]] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


class ChatStream:
    """Iterate over a streaming chat completion.

    Usage:
        stream = client.stream_chat(messages)
        for event in stream:
            print(event.text, end="")
        print(stream.stats.decode_tps)
    """

    def __init__(self, client: LlamaClient, payload: dict[str, Any]):
        self.client = client
        self.payload = payload
        self.stats: GenerationStats | None = None
        self.content = ""
        self.reasoning = ""
        self.raw_chunks: list[dict[str, Any]] = []

    def __iter__(self) -> Iterator[StreamEvent]:
        started = time.perf_counter()
        first_token_at: float | None = None
        tokens_seen = 0
        usage: dict[str, Any] = {}
        timings: dict[str, Any] = {}
        finish_reason: str | None = None

        url = f"{self.client.base_url}/v1/chat/completions"
        try:
            with self.client.http.stream("POST", url, json=self.payload) as response:
                if response.status_code >= 400:
                    body = response.read().decode("utf-8", errors="replace")
                    raise InferenceError(
                        f"Chat request failed ({response.status_code})",
                        status_code=response.status_code,
                        body=body,
                    )

                for line in response.iter_lines():
                    if not line:
                        continue
                    if line.startswith(":"):  # SSE comment / keepalive
                        continue
                    data = line[5:].strip() if line.startswith("data:") else line.strip()
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError:
                        continue

                    self.raw_chunks.append(chunk)
                    if chunk.get("error"):
                        raise InferenceError(f"Server error: {chunk['error']}")

                    if "timings" in chunk:
                        timings = chunk["timings"]
                    if chunk.get("usage"):
                        usage = chunk["usage"]

                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    choice = choices[0]
                    delta = choice.get("delta") or {}
                    text = delta.get("content") or ""
                    thought = (
                        delta.get("reasoning_content")
                        or delta.get("reasoning")
                        or delta.get("thinking")
                        or ""
                    )
                    if choice.get("finish_reason"):
                        finish_reason = choice["finish_reason"]

                    if text or thought:
                        if first_token_at is None:
                            first_token_at = time.perf_counter()
                        tokens_seen += 1
                        if text:
                            self.content += text
                        if thought:
                            self.reasoning += thought
                        yield StreamEvent(text=text, reasoning=thought)
        except httpx.HTTPError as exc:
            raise InferenceError(f"Could not stream from {url}: {exc}") from exc

        wall_ms = (time.perf_counter() - started) * 1000
        ttft_ms = (first_token_at - started) * 1000 if first_token_at else None
        self.stats = stats_from_timings(
            timings=timings,
            usage=usage,
            wall_ms=wall_ms,
            ttft_ms=ttft_ms,
            completion_tokens_seen=tokens_seen,
        )
        self.stats.finish_reason = finish_reason
        yield StreamEvent(finished=True, stats=self.stats)


class LlamaClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8080", timeout: float = 600.0):
        self.base_url = base_url.rstrip("/")
        self.http = httpx.Client(
            timeout=httpx.Timeout(connect=10.0, read=timeout, write=60.0, pool=10.0),
            limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
        )

    # -- discovery --------------------------------------------------------

    def health(self) -> bool:
        try:
            return self.http.get(f"{self.base_url}/health", timeout=3.0).status_code == 200
        except httpx.HTTPError:
            return False

    def props(self) -> dict[str, Any]:
        return self._get("/props")

    def metrics(self) -> str:
        response = self.http.get(f"{self.base_url}/metrics", timeout=10.0)
        response.raise_for_status()
        return response.text

    def slots(self) -> list[dict[str, Any]]:
        data = self._get("/slots")
        return data if isinstance(data, list) else []

    # -- tokenizer --------------------------------------------------------

    def tokenize(self, content: str, *, add_special: bool = False) -> list[int]:
        data = self._post("/tokenize", {"content": content, "add_special": add_special})
        return list(data.get("tokens", []))

    def detokenize(self, tokens: list[int]) -> str:
        data = self._post("/detokenize", {"tokens": tokens})
        return str(data.get("content", ""))

    def token_count(self, content: str) -> int:
        return len(self.tokenize(content))

    # -- generation -------------------------------------------------------

    def _chat_payload(
        self,
        messages: list[dict[str, Any]],
        *,
        stream: bool,
        max_tokens: int | None,
        temperature: float | None,
        top_p: float | None,
        top_k: int | None,
        min_p: float | None,
        repeat_penalty: float | None,
        seed: int | None,
        stop: list[str] | None,
        chat_template_kwargs: dict[str, Any] | None,
        logprobs: bool | None,
        top_logprobs: int | None,
        extra: dict[str, Any] | None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "messages": messages,
            "stream": stream,
            "cache_prompt": True,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if temperature is not None:
            payload["temperature"] = temperature
        if top_p is not None:
            payload["top_p"] = top_p
        if top_k is not None:
            payload["top_k"] = top_k
        if min_p is not None:
            payload["min_p"] = min_p
        if repeat_penalty is not None:
            payload["repeat_penalty"] = repeat_penalty
        if seed is not None:
            payload["seed"] = seed
        if stop:
            payload["stop"] = stop
        if chat_template_kwargs:
            payload["chat_template_kwargs"] = chat_template_kwargs
        if logprobs is not None:
            payload["logprobs"] = logprobs
        if top_logprobs is not None:
            payload["top_logprobs"] = top_logprobs
        if stream:
            payload["stream_options"] = {"include_usage": True}
        if extra:
            payload.update(extra)
        return payload

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int | None = 512,
        temperature: float | None = 0.1,
        top_p: float | None = None,
        top_k: int | None = 50,
        min_p: float | None = None,
        repeat_penalty: float | None = 1.1,
        seed: int | None = None,
        stop: list[str] | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> ChatStream:
        payload = self._chat_payload(
            messages,
            stream=True,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            repeat_penalty=repeat_penalty,
            seed=seed,
            stop=stop,
            chat_template_kwargs=chat_template_kwargs,
            logprobs=None,
            top_logprobs=None,
            extra=extra,
        )
        return ChatStream(self, payload)

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int | None = 512,
        temperature: float | None = 0.1,
        top_p: float | None = None,
        top_k: int | None = 50,
        min_p: float | None = None,
        repeat_penalty: float | None = 1.1,
        seed: int | None = None,
        stop: list[str] | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
        logprobs: bool | None = None,
        top_logprobs: int | None = None,
        extra: dict[str, Any] | None = None,
    ) -> ChatResult:
        payload = self._chat_payload(
            messages,
            stream=False,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            repeat_penalty=repeat_penalty,
            seed=seed,
            stop=stop,
            chat_template_kwargs=chat_template_kwargs,
            logprobs=logprobs,
            top_logprobs=top_logprobs,
            extra=extra,
        )
        started = time.perf_counter()
        data = self._post("/v1/chat/completions", payload)
        wall_ms = (time.perf_counter() - started) * 1000

        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        text = message.get("content") or ""
        reasoning = (
            message.get("reasoning_content") or message.get("reasoning") or message.get("thinking") or ""
        )
        stats = stats_from_timings(
            timings=data.get("timings"),
            usage=data.get("usage"),
            wall_ms=wall_ms,
            ttft_ms=None,
            completion_tokens_seen=_rough_token_count(text + reasoning),
        )
        stats.finish_reason = choice.get("finish_reason")
        return ChatResult(text=text, reasoning=reasoning, stats=stats, raw=data)

    def completion(
        self,
        prompt: str,
        *,
        n_predict: int = 64,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        min_p: float = 0.0,
        repeat_penalty: float = 1.0,
        n_probs: int = 0,
        seed: int | None = None,
        stop: list[str] | None = None,
        cache_prompt: bool = True,
        extra: dict[str, Any] | None = None,
    ) -> CompletionResult:
        payload: dict[str, Any] = {
            "prompt": prompt,
            "n_predict": n_predict,
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p,
            "min_p": min_p,
            "repeat_penalty": repeat_penalty,
            "cache_prompt": cache_prompt,
        }
        if n_probs:
            payload["n_probs"] = n_probs
        if seed is not None:
            payload["seed"] = seed
        if stop:
            payload["stop"] = stop
        if extra:
            payload.update(extra)

        started = time.perf_counter()
        data = self._post("/completion", payload)
        wall_ms = (time.perf_counter() - started) * 1000
        stats = stats_from_timings(
            timings=data.get("timings"),
            usage=None,
            wall_ms=wall_ms,
            ttft_ms=None,
            completion_tokens_seen=len(data.get("tokens") or []),
        )
        return CompletionResult(
            text=str(data.get("content", "")),
            tokens=list(data.get("tokens") or []),
            stats=stats,
            probabilities=list(data.get("completion_probabilities") or []),
            raw=data,
        )

    # -- plumbing ---------------------------------------------------------

    def _get(self, path: str) -> dict[str, Any]:
        response = self.http.get(f"{self.base_url}{path}")
        response.raise_for_status()
        return response.json()

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        response = self.http.post(f"{self.base_url}{path}", json=payload)
        if response.status_code >= 400:
            raise InferenceError(
                f"POST {path} failed ({response.status_code})",
                status_code=response.status_code,
                body=response.text,
            )
        return response.json()

    def close(self) -> None:
        self.http.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def _rough_token_count(text: str) -> int:
    # Only a fallback for servers that omit usage. Real counts come from the API.
    return max(1, len(text) // 4) if text else 0
