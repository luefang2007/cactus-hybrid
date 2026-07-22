"""Rich terminal rendering for the hybrid chat demo."""

from __future__ import annotations

from rich.console import Console, Group
from rich.live import Live
from rich.text import Text


class TurnView:
    """Renders one turn: streamed local answer, verdict, optional cloud replacement."""

    def __init__(self, console: Console) -> None:
        self._console = console
        self._local_label = Text("[local]", style="bold cyan")
        self._local_answer = Text()
        self._reasoning = Text()
        self._cloud_label = Text()
        self._cloud_answer = Text()
        self._live = Live(
            self._render(),
            console=console,
            refresh_per_second=12,
            vertical_overflow="visible",
        )
        self._live.start()

    def _render(self) -> Group:
        parts = []
        if self._reasoning.plain:
            parts.append(Text.assemble(("thinking · ", "dim italic"), self._reasoning))
        parts.append(Text.assemble(self._local_label, (": ", "bold"), self._local_answer))
        if self._cloud_label.plain:
            parts.append(Text.assemble(self._cloud_label, (": ", "bold"), self._cloud_answer))
        return Group(*parts)

    def _refresh(self) -> None:
        self._live.update(self._render())

    def local_delta(self, channel: str, text: str) -> None:
        target = self._reasoning if channel == "reasoning" else self._local_answer
        target.append(text, style="dim italic" if channel == "reasoning" else None)
        self._refresh()

    def verdict(self, confidence: float | None, handoff: bool) -> None:
        if confidence is None:
            self._local_label = Text("[local · no signal]", style="bold yellow")
        else:
            style = "bold red" if handoff else "bold green"
            self._local_label = Text(f"[local · {confidence:.1%}]", style=style)
        if handoff:
            self._local_answer.stylize("strike dim")
            self._cloud_label = Text("[cloud]", style="bold magenta")
        self._refresh()

    def cloud_delta(self, channel: str, text: str) -> None:
        if channel == "answer":
            self._cloud_answer.append(text)
            self._refresh()

    def done(self) -> None:
        self._refresh()
        self._live.stop()
        self._console.print()
