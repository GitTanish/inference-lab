"""Tokenizer explorer.

Tokenization is the first place where "text" stops being text. BPE merges
frequent byte sequences into tokens; the model only ever sees token IDs.
Different languages, code, and emoji tokenize very differently, which directly
affects speed, context usage, and cost.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .client import LlamaClient

console = Console()

DEMO_TEXTS = {
    "English": "The quick brown fox jumps over the lazy dog.",
    "Code": "def add(a, b):\n    return a + b\n",
    "JSON": '{"model": "LFM3", "temperature": 0.1, "stream": true}',
    "Unicode": "Hello 👋 世界 café naïve",
    "Numbers": "17 * 23 = 391; 3.14159; 1,000,000",
}


@dataclass
class TokenPiece:
    index: int
    token_id: int
    piece: str
    cumulative_chars: int

    @property
    def byte_length(self) -> int:
        return len(self.piece.encode("utf-8"))


def tokenize_with_pieces(client: LlamaClient, text: str) -> list[TokenPiece]:
    tokens = client.tokenize(text, add_special=False)
    pieces: list[TokenPiece] = []
    previous = ""
    for index, token_id in enumerate(tokens):
        decoded = client.detokenize(tokens[: index + 1])
        piece = decoded.removeprefix(previous)
        previous = decoded
        pieces.append(TokenPiece(index, token_id, piece, len(decoded)))
    return pieces


def _style_for(piece: str) -> str:
    if not piece:
        return "dim"
    if piece.strip() == "":
        return "blue"
    if piece.startswith("<|") and piece.endswith("|>"):
        return "magenta"
    if any(ord(char) > 127 for char in piece):
        return "yellow"
    if piece.isdigit():
        return "green"
    return "white"


def _display(piece: str) -> str:
    if piece == "":
        return "[dim]<empty>[/]"
    return repr(piece)


def render_text(client: LlamaClient, text: str, *, max_tokens: int = 200) -> dict[str, float]:
    pieces = tokenize_with_pieces(client, text)
    char_count = len(text)
    byte_count = len(text.encode("utf-8"))
    token_count = len(pieces)

    console.print(
        Panel.fit(
            f"[bold]{token_count}[/] tokens  ·  {char_count} characters  ·  {byte_count} bytes\n"
            f"{char_count / token_count:.2f} chars/token  ·  {byte_count / token_count:.2f} bytes/token"
            if token_count
            else "no tokens",
            title="tokenization",
            border_style="cyan",
        )
    )

    table = Table(header_style="bold", show_lines=False)
    table.add_column("#", justify="right", style="dim")
    table.add_column("id", justify="right", style="cyan")
    table.add_column("piece", style="white")
    table.add_column("chars", justify="right")
    table.add_column("bytes", justify="right")
    table.add_column("progress", justify="right", style="dim")

    for piece in pieces[:max_tokens]:
        table.add_row(
            str(piece.index),
            str(piece.token_id),
            _display(piece.piece),
            str(len(piece.piece)),
            str(piece.byte_length),
            f"{piece.cumulative_chars}/{char_count}",
        )
    console.print(table)
    if len(pieces) > max_tokens:
        console.print(f"[dim]… {len(pieces) - max_tokens} more tokens not shown[/]")

    return {
        "tokens": token_count,
        "chars": char_count,
        "bytes": byte_count,
        "chars_per_token": char_count / token_count if token_count else 0.0,
        "bytes_per_token": byte_count / token_count if token_count else 0.0,
    }


def render_demo(client: LlamaClient) -> None:
    table = Table(title="Tokenizer across content types", header_style="bold")
    table.add_column("content")
    table.add_column("text")
    table.add_column("tokens", justify="right")
    table.add_column("chars", justify="right")
    table.add_column("chars/token", justify="right")
    table.add_column("bytes/token", justify="right")

    for label, text in DEMO_TEXTS.items():
        tokens = client.tokenize(text, add_special=False)
        chars = len(text)
        byte_count = len(text.encode("utf-8"))
        display_text = text.replace("\n", "\\n")
        if len(display_text) > 44:
            display_text = display_text[:41] + "..."
        table.add_row(
            label,
            repr(display_text),
            str(len(tokens)),
            str(chars),
            f"{chars / len(tokens):.2f}" if tokens else "-",
            f"{byte_count / len(tokens):.2f}" if tokens else "-",
        )
    console.print(table)
    console.print(
        Panel(
            "[bold]What to notice[/]\n"
            "• Whitespace is usually glued to the following word (' world'), not a separate token.\n"
            "• Code and JSON have many short, punctuation-heavy tokens.\n"
            "• Emoji and non-Latin scripts often cost several tokens per character.\n"
            "• Context windows, latency, and cost are all measured in tokens, not characters.\n\n"
            "[dim]Run `ilab tokens \"your text\"` to see every token and its ID.[/]",
            border_style="yellow",
        )
    )


def read_text_file(path: Path, *, limit: int = 20_000) -> str:
    text = path.read_text(encoding="utf-8", errors="replace")
    return text[:limit]


def run_text(client: LlamaClient, text: str, *, max_tokens: int = 200) -> None:
    if not text:
        console.print("[yellow]no text supplied[/]")
        return
    render_text(client, text, max_tokens=max_tokens)
