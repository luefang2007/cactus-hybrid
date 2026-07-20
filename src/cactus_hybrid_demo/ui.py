"""Rich terminal presentation; no inference or routing policy lives here."""

from __future__ import annotations

from rich.console import Console, Group
from rich.live import Live
from rich.text import Text

from .reasoning import one_line


class TurnView:
    def __init__(self, console: Console) -> None:
        self._console = console
        self._thinking = ""
        self._answer = ""
        self._cloud = ""
        self._confidence: float | None = None
        self._thinking_collapsed = False
        self._struck = False
        self._status = ""
        self._live = Live(
            self._render(),
            console=console,
            refresh_per_second=16,
            transient=False,
            vertical_overflow="visible",
        )

    @property
    def thinking(self) -> str:
        return self._thinking

    @property
    def answer(self) -> str:
        return self._answer

    @property
    def cloud(self) -> str:
        return self._cloud

    def __enter__(self) -> TurnView:
        self._live.start()
        return self

    def __exit__(self, *_exc) -> None:
        self._live.update(self._render(), refresh=True)
        self._live.stop()

    def append_local(self, channel: str, text: str) -> None:
        if channel == "thinking":
            self._thinking += text
        else:
            self._answer += text
        self._live.update(self._render())

    def finish_local(self, confidence: float) -> None:
        self._confidence = confidence
        self._thinking_collapsed = True
        self._live.update(self._render(), refresh=True)

    def begin_handoff(self) -> None:
        self._struck = True
        self._live.update(self._render(), refresh=True)

    def append_cloud(self, text: str) -> None:
        self._cloud += text
        self._live.update(self._render())

    def handoff_failed(self, message: str) -> None:
        self._struck = False
        self._status = f"cloud failed: {message}; kept local"
        self._live.update(self._render(), refresh=True)

    def set_status(self, message: str) -> None:
        self._status = message
        self._live.update(self._render(), refresh=True)

    def _render(self):
        lines = []
        if self._thinking:
            content = one_line(self._thinking) if self._thinking_collapsed else self._thinking
            lines.append(Text.assemble(("[thinking]: ", "dim"), (content, "dim italic")))

        confidence = "" if self._confidence is None else f" · {self._confidence:.1%}"
        label = Text(f"[local{confidence}]: ", style="bold blue")
        local = Text(self._answer or "…", style="strike dim" if self._struck else "")
        lines.append(Text.assemble(label, local))

        if self._struck or self._cloud:
            lines.append(Text.assemble(("[cloud]: ", "bold green"), self._cloud or "…"))
        if self._status:
            lines.append(Text(self._status, style="yellow"))
        return Group(*lines)
