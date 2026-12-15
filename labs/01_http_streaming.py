"""Lab 01 - Raw HTTP streaming and TTFT.

This lab deliberately does not use the project's LlamaClient. It speaks HTTP
and SSE directly so you can see what "streaming from a local model" actually
looks like on the wire.

Run:
    .venv\\Scripts\\python labs\\01_http_streaming.py
    .venv\\Scripts\\python labs\\01_http_streaming.py --base-url http://127.0.0.1:8080

What to watch:
    * the JSON request body (messages, max_tokens, chat_template_kwargs),
    * each `data: {...}` line from the server,
    * TTFT vs. total time,
    * tokens/second after the first token.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import httpx

from inference_lab.config import default_server_config, resolve_model
from inference_lab.server import LlamaServer


def stream_once(base_url: str, prompt: str, max_tokens: int) -> None:
    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.1,
        "top_p": 0.95,
        "top_k": 50,
        "min_p": 0.05,
        "repeat_penalty": 1.1,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    url = f"{base_url.rstrip('/')}/v1/chat/completions"

    print("POST", url)
    print(json.dumps(payload, indent=2))
    print("\n--- stream ---\n")

    started = time.perf_counter()
    first_token_at: float | None = None
    chunks = 0
    completion_tokens = 0
    usage: dict = {}
    timings: dict = {}

    with httpx.Client(timeout=None) as client, client.stream(
        "POST", url, json=payload
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines():
                if not line:
                    continue
                if line.startswith(":"):  # keepalive comment
                    print("[keepalive]", line)
                    continue
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break

                chunk = json.loads(data)
                chunks += 1
                if "usage" in chunk and chunk["usage"]:
                    usage = chunk["usage"]
                if "timings" in chunk:
                    timings = chunk["timings"]

                for choice in chunk.get("choices", []):
                    delta = choice.get("delta") or {}
                    text = delta.get("content") or ""
                    thought = delta.get("reasoning_content") or ""
                    if thought:
                        print(f"\n[thinking] {thought!r}")
                    if text:
                        if first_token_at is None:
                            first_token_at = time.perf_counter()
                        completion_tokens += 1
                        print(text, end="", flush=True)

    total = time.perf_counter() - started
    print("\n\n--- measurements ---")
    if first_token_at is not None:
        ttft = first_token_at - started
        print(f"TTFT:              {ttft * 1000:.0f} ms")
        if completion_tokens > 1:
            tpot = (total - ttft) / (completion_tokens - 1)
            print(f"TPOT:              {tpot * 1000:.1f} ms/token")
            print(f"decode rate:       {1 / tpot:.1f} tok/s")
    print(f"total wall time:   {total:.2f} s")
    print(f"SSE chunks:        {chunks}")
    print(f"content tokens:    {completion_tokens}")
    if usage:
        print(f"server usage:      {usage}")
    if timings:
        print(f"server timings:    {timings}")
    print(
        "\nNote: content tokens are counted from SSE deltas, which may differ "
        "slightly from the server's token count."
    )


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", default="Explain what a token is in two sentences.")
    parser.add_argument("--max-tokens", type=int, default=80)
    parser.add_argument("--base-url", default=None, help="reuse an existing server")
    parser.add_argument("--ctx", type=int, default=2048)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    if args.base_url:
        stream_once(args.base_url, args.prompt, args.max_tokens)
        return 0

    model = resolve_model()
    config = default_server_config(model, ctx=args.ctx, threads=args.threads, port=0)
    print(f"starting private llama-server for {model.name} ...")
    with LlamaServer(config) as server:
        print(f"ready at {server.base_url} (RSS {server.rss_mb():.0f} MB)\n")
        stream_once(server.base_url, args.prompt, args.max_tokens)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
