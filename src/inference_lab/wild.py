"""``ilab wild``: a sampling-chaos tournament.

One prompt, six contestants, each with a deranged system prompt AND deranged
sampling settings. Every reply is scored on surface chaos (lexical diversity,
word length, punctuation drama) — *not* quality. The leaderboard is the lesson:
wilder sampling produces wilder text, up to the point it stops being text.

Run it: ``ilab wild`` or ``ilab wild "your prompt here"``.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from .client import InferenceError, LlamaClient
from .config import DATA_DIR

console = Console()

WILD_DIR = DATA_DIR / "wild"

DEFAULT_PROMPT = (
    "Write a short story in about 3 sentences about a toaster that gains "
    "consciousness and decides to change its life."
)


@dataclass
class Contestant:
    name: str
    blurb: str
    system: str
    temperature: float
    top_k: int
    top_p: float
    min_p: float
    repeat_penalty: float


# The extremes are the point: greedy (0) vs. full-distribution dice-rolling (2.0),
# and a repeat penalty *below* 1.0, which in llama.cpp rewards repetition.
CONTESTANTS: list[Contestant] = [
    Contestant(
        "The Robot",
        "greedy decoding; the same prompt always gets the same story",
        "You are a precise storyteller. One plain fact per sentence. No adjectives.",
        0.0, 0, 1.0, 0.0, 1.0,
    ),
    Contestant(
        "The Poet",
        "hot and lyrical; the tail of the distribution is where the metaphors live",
        "You are a lyrical poet. Every sentence must contain a vivid metaphor.",
        1.3, 80, 0.98, 0.02, 1.1,
    ),
    Contestant(
        "The Pirate",
        "salty, loud, and slightly too enthusiastic about the plot",
        "You are a pirate captain narrating your greatest adventure. Arrr.",
        1.1, 50, 0.95, 0.05, 1.15,
    ),
    Contestant(
        "Deadline Panic",
        "breaking-news energy at temp 1.6 with no filters to hide behind",
        "You are a panicked breaking-news reporter filing this story RIGHT NOW.",
        1.6, 0, 1.0, 0.0, 1.25,
    ),
    Contestant(
        "Broken Record",
        "repeat penalty 0.85 < 1.0: llama.cpp now *rewards* saying things again",
        "You tell stories in a hypnotic, looping rhythm, like a scratched record.",
        0.9, 40, 0.90, 0.10, 0.85,
    ),
    Contestant(
        "Professor Unhinged",
        "temperature 2.0, no top-k, no top-p, no mercy: the full distribution",
        "You are a mad scientist explaining your latest experiment to a nervous crowd.",
        2.0, 0, 1.0, 0.0, 1.0,
    ),
]


# ---------------------------------------------------------------------------
# Scoring (pure functions — the testable half of the chaos)
# ---------------------------------------------------------------------------

_WORD = re.compile(r"[A-Za-z']+")


def score_breakdown(text: str) -> dict[str, float]:
    """Surface-chaos components for one reply. ``score`` is 0..100.

    Wildness is *not* quality: gibberish can score high. That is the lesson.
    """
    words = [word.lower() for word in _WORD.findall(text)]
    if not words:
        return {"score": 0.0, "diversity": 0.0, "avg_word_len": 0.0, "drama": 0.0}

    diversity = len(set(words)) / len(words)  # type-token ratio; repetition sinks it
    avg_len = sum(len(word) for word in words) / len(words)
    drama = min(sum(text.count(mark) for mark in "!?—…") / len(words) * 2, 1.0)
    score = 100.0 * (0.7 * diversity + 0.2 * min(avg_len / 8, 1.0) + 0.1 * drama)
    return {
        "score": round(score, 1),
        "diversity": round(diversity, 3),
        "avg_word_len": round(avg_len, 2),
        "drama": round(drama, 3),
    }


def wildness_score(text: str) -> float:
    return score_breakdown(text)["score"]


def leaderboard(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Results sorted by wildness, highest first."""
    return sorted(results, key=lambda row: row["score"], reverse=True)


def pick_winner(results: list[dict[str, Any]]) -> dict[str, Any] | None:
    ranked = leaderboard(results)
    return ranked[0] if ranked else None


# ---------------------------------------------------------------------------
# The tournament
# ---------------------------------------------------------------------------


def run_tournament(
    client: LlamaClient,
    prompt: str,
    *,
    max_tokens: int = 64,
    seed: int | None = None,
    save: bool = True,
) -> list[dict[str, Any]]:
    console.print(
        Panel.fit(
            f"[bold]Chaos tournament[/] · {len(CONTESTANTS)} contestants · "
            f"max {max_tokens} tokens each\n[italic]{escape(prompt)}[/]",
            border_style="magenta",
        )
    )

    results: list[dict[str, Any]] = []
    for contestant in CONTESTANTS:
        row: dict[str, Any] = {
            "contestant": contestant.name,
            "blurb": contestant.blurb,
            "system": contestant.system,
            "temperature": contestant.temperature,
            "top_k": contestant.top_k,
            "top_p": contestant.top_p,
            "min_p": contestant.min_p,
            "repeat_penalty": contestant.repeat_penalty,
            "text": "",
            "score": 0.0,
            "breakdown": score_breakdown(""),
            "decode_tps": None,
            "completion_tokens": 0,
            "error": None,
        }
        try:
            result = client.chat(
                [
                    {"role": "system", "content": contestant.system},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=max_tokens,
                temperature=contestant.temperature,
                top_k=contestant.top_k,
                top_p=contestant.top_p,
                min_p=contestant.min_p,
                repeat_penalty=contestant.repeat_penalty,
                seed=seed,
                chat_template_kwargs={"enable_thinking": False},
            )
            row["text"] = result.text
            row["breakdown"] = score_breakdown(result.text)
            row["score"] = row["breakdown"]["score"]
            if result.stats is not None:
                row["decode_tps"] = result.stats.decode_tps
                row["completion_tokens"] = result.stats.completion_tokens
        except InferenceError as exc:
            # A contestant melting down is data, not a reason to stop the show.
            row["error"] = str(exc)
        results.append(row)
        _show_contestant(row)

    _show_leaderboard(results)

    if save:
        _save(prompt, results, max_tokens=max_tokens, seed=seed)
    return results


def _show_contestant(row: dict[str, Any]) -> None:
    title = f"{row['contestant']} · wildness {row['score']:.1f}"
    if row["error"]:
        body = f"[red]melted down:[/] {escape(row['error'])}"
    else:
        body = escape(row["text"] or "(silence)")
    settings = (
        f"[dim]{escape(row['blurb'])}\n"
        f"T={row['temperature']} top_k={row['top_k']} top_p={row['top_p']} "
        f"min_p={row['min_p']} rep={row['repeat_penalty']}"
        + (f" · {row['decode_tps']:.1f} tok/s" if row["decode_tps"] else "")
        + "[/]"
    )
    console.print(Panel(f"{body}\n{settings}", title=title, border_style="magenta"))


def _show_leaderboard(results: list[dict[str, Any]]) -> None:
    table = Table(title="Wildness leaderboard (chaos, not quality)", header_style="bold")
    table.add_column("#", justify="right", style="dim")
    table.add_column("contestant")
    table.add_column("temp", justify="right")
    table.add_column("diversity", justify="right")
    table.add_column("wildness", justify="right", style="magenta")
    table.add_column("tok/s", justify="right", style="green")
    for rank, row in enumerate(leaderboard(results), start=1):
        crown = " 👑" if rank == 1 and not row["error"] else ""
        table.add_row(
            str(rank),
            f"{row['contestant']}{crown}",
            f"{row['temperature']:.1f}",
            f"{row['breakdown']['diversity']:.2f}",
            f"{row['score']:.1f}",
            f"{row['decode_tps']:.1f}" if row["decode_tps"] else "-",
        )
    console.print(table)
    winner = pick_winner(results)
    if winner is not None:
        console.print(
            Panel(
                f"[bold]Winner: {escape(winner['contestant'])}[/] — wildness "
                f"{winner['score']:.1f}. Remember: the score measures how *unlike* "
                "itself the text is (diversity + long words + punctuation drama), "
                "not whether anyone would publish it.\n"
                "[dim]Try again with --seed 7, or run a rival prompt: "
                "ilab wild \"Explain photosynthesis as a heist\"[/]",
                title="verdict",
                border_style="yellow",
            )
        )


def _save(
    prompt: str,
    results: list[dict[str, Any]],
    *,
    max_tokens: int,
    seed: int | None,
) -> None:
    WILD_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    payload = {
        "prompt": prompt,
        "seed": seed,
        "max_tokens": max_tokens,
        "results": results,
    }
    json_path = WILD_DIR / f"wild-{stamp}.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md_lines = [f"# Wild tournament — {stamp}", "", f"**Prompt:** {prompt}", ""]
    for row in leaderboard(results):
        md_lines += [
            f"## {row['contestant']} — wildness {row['score']:.1f}",
            "",
            f"*{row['blurb']}* · T={row['temperature']} top_k={row['top_k']} "
            f"top_p={row['top_p']} min_p={row['min_p']} rep={row['repeat_penalty']}",
            "",
            row["text"] or f"_(melted down: {row['error']})_",
            "",
        ]
    md_path = WILD_DIR / f"wild-{stamp}.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    console.print(f"[dim]saved {json_path}\nsaved {md_path}[/]")
