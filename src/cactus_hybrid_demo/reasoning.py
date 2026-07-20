"""Normalize Gemma's thinking block into thinking and answer channels."""

from __future__ import annotations

import re
from collections.abc import Iterable

_THINK_RE = re.compile(r"<think>\s*(.*?)\s*</think>\s*", re.DOTALL | re.IGNORECASE)


def split_thinking(text: str) -> tuple[str, str]:
    """Return ``(thinking, answer)`` from a completed response."""
    matches = _THINK_RE.findall(text)
    thinking = "\n\n".join(part.strip() for part in matches if part.strip())
    answer = _THINK_RE.sub("", text).strip()
    return thinking, answer


def one_line(text: str, limit: int = 120) -> str:
    line = " ".join(text.split())
    if len(line) <= limit:
        return line
    return line[: max(0, limit - 1)].rstrip() + "…"


class ThinkingStreamParser:
    """Incrementally split literal ``<think>`` blocks, including split tags."""

    _OPEN = "<think>"
    _CLOSE = "</think>"

    def __init__(self) -> None:
        self._buffer = ""
        self._thinking = False

    def feed(self, chunk: str) -> Iterable[tuple[str, str]]:
        self._buffer += chunk
        marker = self._CLOSE if self._thinking else self._OPEN
        while True:
            index = self._buffer.lower().find(marker)
            if index >= 0:
                if index:
                    yield ("thinking" if self._thinking else "answer", self._buffer[:index])
                self._buffer = self._buffer[index + len(marker) :]
                self._thinking = not self._thinking
                marker = self._CLOSE if self._thinking else self._OPEN
                continue

            keep = _possible_marker_suffix(self._buffer, marker)
            emit = self._buffer[:-keep] if keep else self._buffer
            if emit:
                yield ("thinking" if self._thinking else "answer", emit)
            self._buffer = self._buffer[-keep:] if keep else ""
            return

    def finish(self) -> Iterable[tuple[str, str]]:
        if self._buffer:
            yield ("thinking" if self._thinking else "answer", self._buffer)
        self._buffer = ""


def _possible_marker_suffix(text: str, marker: str) -> int:
    lower = text.lower()
    for length in range(min(len(lower), len(marker) - 1), 0, -1):
        if lower.endswith(marker[:length]):
            return length
    return 0
