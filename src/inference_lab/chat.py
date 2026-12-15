"""Streaming chat REPL.

This is the "instrument panel" for the lab. It shows the token stream, thinking
tokens (when enabled), and live latency/throughput numbers.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.text import Text

from .client import ChatStream, InferenceError, LlamaClient
from .config import (
    DATA_DIR,
    ServerConfig,
    default_server_config,
    resolve_model,
)
from .metrics import GenerationStats, format_ms, format_rate
from .server import LlamaServer

console = Console()

DEFAULT_SYSTEM = "You are a helpful, concise assistant."

HELP_TEXT = """[bold]Chat commands[/]
  /help                 show this help
  /reset                clear the conversation (keeps the system prompt)
  /system <text>        replace the system prompt
  /stats                show the last and cumulative metrics
  /think on|off         enable/disable the model's reasoning trace
  /temp <float>         temperature (0 = greedy)
  /top-p <float>        nucleus sampling
  /top-k <int>          top-k sampling (0 = disabled)
  /min-p <float>        min-p sampling
  /repeat <float>       repetition penalty
  /max-tokens <int>     maximum tokens per reply
  /seed <int|random>    sampling seed
  /tokens               estimate prompt tokens and context usage
  /model                show model/context information
  /save <file>          save the conversation as Markdown
  /quit                 exit
"""


@dataclass
class Settings:
    temperature: float = 0.1
    top_p: float = 0.95
    top_k: int = 50
    min_p: float = 0.05
    repeat_penalty: float = 1.1
    max_tokens: int = 256
    seed: int | None = None
    thinking: bool = False


@dataclass
class SessionTotals:
    requests: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    wall_ms: float = 0.0
    decode_rates: list[float] = field(default_factory=list)

    def add(self, stats: GenerationStats | None) -> None:
        if stats is None:
            return
        self.requests += 1
        self.prompt_tokens += stats.prompt_tokens
        self.completion_tokens += stats.completion_tokens
        self.wall_ms += stats.total_ms
        if stats.decode_tps:
            self.decode_rates.append(stats.decode_tps)


def _stats_line(stats: GenerationStats | None) -> Text:
    if stats is None:
        return Text("no stats", style="dim")
    text = Text()
    text.append(f"TTFT {format_ms(stats.ttft_ms)}", style="cyan")
    text.append("  ·  ")
    text.append(f"decode {format_rate(stats.decode_tps)}", style="green")
    text.append("  ·  ")
    text.append(f"prefill {format_rate(stats.prefill_tps)}", style="magenta")
    text.append("  ·  ")
    text.append(
        f"{stats.completion_tokens} out / {stats.prompt_tokens} in",
        style="yellow",
    )
    text.append("  ·  ")
    text.append(f"{stats.total_ms / 1000:.2f}s", style="dim")
    return text


def _estimate_tokens(client: LlamaClient, messages: list[dict]) -> int:
    total = 0
    for message in messages:
        total += client.token_count(str(message.get("content", ""))) + 6
    return total


class ChatSession:
    def __init__(
        self,
        client: LlamaClient,
        *,
        model_label: str,
        ctx: int,
        settings: Settings,
    ):
        self.client = client
        self.model_label = model_label
        self.ctx = ctx
        self.settings = settings
        self.system_prompt = DEFAULT_SYSTEM
        self.messages: list[dict] = []
        self.last_stats: GenerationStats | None = None
        self.totals = SessionTotals()
        self._reset_messages()

    def _reset_messages(self) -> None:
        self.messages = [{"role": "system", "content": self.system_prompt}]

    def _trim_context(self) -> None:
        budget = max(self.ctx - self.settings.max_tokens - 32, 128)
        while len(self.messages) > 2:
            if _estimate_tokens(self.client, self.messages) <= budget:
                break
            # Drop the oldest non-system message.
            del self.messages[1]
            console.print("[dim]… trimmed the oldest turn to fit the context window[/]")

    def _chat_template_kwargs(self) -> dict:
        return {"enable_thinking": self.settings.thinking}

    def send(self, user_text: str) -> None:
        self.messages.append({"role": "user", "content": user_text})
        self._trim_context()

        console.print()
        console.print("[bold green]assistant[/]")
        stream: ChatStream = self.client.stream_chat(
            self.messages,
            max_tokens=self.settings.max_tokens,
            temperature=self.settings.temperature,
            top_p=self.settings.top_p,
            top_k=self.settings.top_k,
            min_p=self.settings.min_p,
            repeat_penalty=self.settings.repeat_penalty,
            seed=self.settings.seed,
            chat_template_kwargs=self._chat_template_kwargs(),
        )

        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        thinking_header = False
        content_started = False

        try:
            for event in stream:
                if event.finished:
                    break
                if event.reasoning:
                    if not thinking_header:
                        console.print("[dim italic]thinking…[/]")
                        thinking_header = True
                    reasoning_parts.append(event.reasoning)
                    console.print(escape(event.reasoning), end="", style="dim italic", highlight=False)
                    console.print("", end="")
                if event.text:
                    if thinking_header and not content_started:
                        console.print("\n[dim]— answer —[/]")
                    content_started = True
                    content_parts.append(event.text)
                    console.print(escape(event.text), end="", highlight=False)
        except KeyboardInterrupt:
            console.print("\n[yellow]interrupted[/]")
        except InferenceError as exc:
            console.print(f"\n[red]{exc}[/]")
            if exc.body:
                console.print(f"[dim]{escape(exc.body[:1000])}[/]")
            self.messages.pop()
            return

        console.print()
        stats = stream.stats
        self.last_stats = stats
        self.totals.add(stats)
        console.print(_stats_line(stats))

        answer = "".join(content_parts)
        if not answer and reasoning_parts:
            answer = "".join(reasoning_parts)
        self.messages.append({"role": "assistant", "content": answer})

    def handle_command(self, line: str) -> bool:
        """Return False when the session should exit."""
        parts = line.strip().split(maxsplit=1)
        command = parts[0].lower()
        argument = parts[1].strip() if len(parts) > 1 else ""

        if command in {"/quit", "/exit", "/q"}:
            return False
        if command == "/help":
            console.print(HELP_TEXT)
        elif command == "/reset":
            self._reset_messages()
            self.totals = SessionTotals()
            self.last_stats = None
            console.print("[dim]conversation cleared[/]")
        elif command == "/system":
            if not argument:
                console.print(f"[dim]system:[/] {escape(self.system_prompt)}")
            else:
                self.system_prompt = argument
                self._reset_messages()
                console.print("[dim]system prompt updated; conversation cleared[/]")
        elif command == "/stats":
            self.show_stats()
        elif command == "/think":
            value = argument.lower()
            if value in {"on", "1", "true", "yes"}:
                self.settings.thinking = True
            elif value in {"off", "0", "false", "no"}:
                self.settings.thinking = False
            else:
                console.print("[yellow]usage: /think on|off[/]")
            console.print(f"[dim]thinking = {self.settings.thinking}[/]")
        elif command == "/temp":
            self.settings.temperature = _parse_float(argument, self.settings.temperature)
        elif command == "/top-p":
            self.settings.top_p = _parse_float(argument, self.settings.top_p)
        elif command == "/top-k":
            self.settings.top_k = _parse_int(argument, self.settings.top_k)
        elif command == "/min-p":
            self.settings.min_p = _parse_float(argument, self.settings.min_p)
        elif command == "/repeat":
            self.settings.repeat_penalty = _parse_float(argument, self.settings.repeat_penalty)
        elif command == "/max-tokens":
            self.settings.max_tokens = _parse_int(argument, self.settings.max_tokens)
        elif command == "/seed":
            if argument.lower() in {"random", "rand", "none", ""}:
                self.settings.seed = None
            else:
                self.settings.seed = _parse_int(argument, self.settings.seed or 0)
            console.print(f"[dim]seed = {self.settings.seed if self.settings.seed is not None else 'random'}[/]")
        elif command == "/tokens":
            estimate = _estimate_tokens(self.client, self.messages)
            console.print(
                f"[dim]~{estimate} prompt tokens of {self.ctx} context "
                f"({estimate / self.ctx * 100:.0f}%)[/]"
            )
        elif command == "/model":
            self.show_model()
        elif command == "/save":
            self.save(argument or str(DATA_DIR / "chat.md"))
        else:
            console.print(f"[yellow]unknown command {escape(command)}; try /help[/]")
        return True

    def show_stats(self) -> None:
        last = self.last_stats
        totals = self.totals
        rows = []
        if last:
            rows.append(
                f"last: TTFT {format_ms(last.ttft_ms)} · decode {format_rate(last.decode_tps)} · "
                f"prefill {format_rate(last.prefill_tps)} · {last.completion_tokens} tokens in {last.total_ms / 1000:.2f}s"
            )
        else:
            rows.append("last: no requests yet")
        avg_decode = (
            sum(totals.decode_rates) / len(totals.decode_rates) if totals.decode_rates else None
        )
        rows.append(
            f"session: {totals.requests} requests · {totals.completion_tokens} generated · "
            f"{totals.prompt_tokens} prompt · avg decode {format_rate(avg_decode)}"
        )
        console.print(Panel("\n".join(rows), title="metrics", border_style="cyan"))

    def show_model(self) -> None:
        rows = [
            f"model: {escape(self.model_label)}",
            f"context: {self.ctx} tokens",
            (
                f"sampling: temp={self.settings.temperature} top_p={self.settings.top_p} "
                f"top_k={self.settings.top_k} min_p={self.settings.min_p} "
                f"repeat={self.settings.repeat_penalty}"
            ),
            f"thinking: {self.settings.thinking}",
        ]
        console.print(Panel("\n".join(rows), title="model", border_style="magenta"))

    def save(self, path: str) -> None:
        target = Path(path).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        lines = [f"# Chat with {self.model_label}", ""]
        for message in self.messages:
            role = message["role"]
            if role == "system":
                continue
            lines.append(f"**{role}:** {message['content']}")
            lines.append("")
        target.write_text("\n".join(lines), encoding="utf-8")
        console.print(f"[dim]saved to {target}[/]")


def _parse_float(value: str, current: float) -> float:
    try:
        parsed = float(value)
    except ValueError:
        console.print(f"[yellow]not a number: {escape(value)}[/]")
        return current
    console.print(f"[dim]={parsed}[/]")
    return parsed


def _parse_int(value: str, current: int) -> int:
    try:
        parsed = int(value)
    except ValueError:
        console.print(f"[yellow]not an integer: {escape(value)}[/]")
        return current
    console.print(f"[dim]={parsed}[/]")
    return parsed


def run_chat(
    *,
    model_value: str | None = None,
    base_url: str | None = None,
    ctx: int = 8192,
    threads: int = 4,
    settings: Settings | None = None,
    system_prompt: str = DEFAULT_SYSTEM,
) -> None:
    settings = settings or Settings()
    server: LlamaServer | None = None
    client: LlamaClient | None = None

    try:
        if base_url:
            client = LlamaClient(base_url)
            if not client.health():
                raise RuntimeError(f"No healthy llama-server at {base_url}")
            model_label = base_url
        else:
            model_path = resolve_model(model_value)
            config: ServerConfig = default_server_config(
                model_path, ctx=ctx, threads=threads, port=0
            )
            console.print(
                f"[dim]starting llama-server · {model_path.name} · ctx {ctx} · threads {threads}[/]"
            )
            server = LlamaServer(config)
            with console.status("[cyan]loading model…[/]", spinner="dots"):
                server.start()
            client = LlamaClient(server.base_url)
            model_label = model_path.name
            console.print(
                f"[green]ready[/] · {server.base_url} · RSS {server.rss_mb():.0f} MB"
            )

        props = client.props()
        ctx_tokens = int(
            props.get("default_generation_settings", {}).get("n_ctx")
            or props.get("n_ctx")
            or ctx
        )
        session = ChatSession(
            client,
            model_label=model_label,
            ctx=ctx_tokens,
            settings=settings,
        )
        session.system_prompt = system_prompt
        session._reset_messages()

        console.print(
            Panel.fit(
                f"[bold]Inference Lab[/] · {escape(model_label)}\n"
                f"ctx {ctx_tokens} · temp {settings.temperature} · thinking {'on' if settings.thinking else 'off'}\n"
                "[dim]Type /help for commands, /quit to exit.[/]",
                border_style="green",
            )
        )

        _repl(session)
    finally:
        if client is not None:
            client.close()
        if server is not None:
            server.stop()


def _repl(session: ChatSession) -> None:
    history_path = DATA_DIR / "chat_history.txt"
    history_path.parent.mkdir(parents=True, exist_ok=True)

    interactive = sys.stdin.isatty()
    prompt_session = None
    if interactive:
        try:
            from prompt_toolkit import PromptSession
            from prompt_toolkit.history import FileHistory

            prompt_session = PromptSession(history=FileHistory(str(history_path)))
        except Exception:
            prompt_session = None

    while True:
        try:
            if prompt_session is not None:
                line = prompt_session.prompt("you › ")
            else:
                line = input("you › ")
        except (EOFError, KeyboardInterrupt):
            console.print()
            break

        line = line.strip()
        if not line:
            continue
        if line.startswith("/"):
            if not session.handle_command(line):
                break
            continue
        session.send(line)


def summarize_settings(settings: Settings) -> str:
    return (
        f"temp={settings.temperature} top_p={settings.top_p} top_k={settings.top_k} "
        f"min_p={settings.min_p} repeat={settings.repeat_penalty}"
    )
