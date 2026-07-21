"""The two confidence transports defined in spec/confidence-transport.md.

Structured: a top-level ``"confidence"`` float on the chat-completions
response (final SSE chunk when streaming), or ``kv_transfer_params.confidence``
on engines that deliver it through a KV connector (vLLM).

In-band: engines whose servers cannot carry extra fields append a trailer as
the final line of the assistant content: ``[[hybrid:confidence=0.7812]]``.
"""

from __future__ import annotations

import re
from typing import Any

TRAILER_RE = re.compile(r"\n?\[\[hybrid:confidence=([01]\.\d{4})\]\]\s*\Z")

# Longest text a trailer can occupy, used to bound streaming hold-back.
_TRAILER_MAX = len("\n[[hybrid:confidence=0.0000]]") + 8


def format_trailer(confidence: float) -> str:
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence must be between 0 and 1")
    return f"\n[[hybrid:confidence={confidence:.4f}]]"


def split_trailer(text: str) -> tuple[str, float | None]:
    """Strip a trailing confidence marker; return (clean_text, confidence)."""
    match = TRAILER_RE.search(text)
    if not match:
        return text, None
    return text[: match.start()], float(match.group(1))


def extract_structured(payload: dict[str, Any]) -> float | None:
    """Pull a structured confidence out of a chat-completions object/chunk."""
    for candidate in (
        payload.get("confidence"),
        (payload.get("kv_transfer_params") or {}).get("confidence"),
    ):
        if isinstance(candidate, (int, float)):
            return float(candidate)
    for choice in payload.get("choices") or []:
        candidate = choice.get("confidence")
        if isinstance(candidate, (int, float)):
            return float(candidate)
    return None


class TrailerStripper:
    """Incremental filter that keeps a possible trailer out of streamed text.

    ``feed`` returns text that is safe to display; ``finish`` returns any
    held-back remainder plus the parsed confidence, if a trailer was present.
    """

    def __init__(self) -> None:
        self._buffer = ""

    def feed(self, chunk: str) -> str:
        self._buffer += chunk
        # Everything beyond the last possible trailer start is safe to emit.
        # If the tail holds no "[", nothing in it can begin a trailer.
        tail = self._buffer[-_TRAILER_MAX:]
        if "[" not in tail:
            safe, self._buffer = self._buffer, ""
            return safe
        cut = max(len(self._buffer) - _TRAILER_MAX, 0)
        bracket = self._buffer.find("[", cut)
        newline = self._buffer.rfind("\n", cut, bracket)
        start = newline if newline != -1 else bracket
        safe, self._buffer = self._buffer[:start], self._buffer[start:]
        return safe

    def finish(self) -> tuple[str, float | None]:
        remainder, confidence = split_trailer(self._buffer)
        self._buffer = ""
        return remainder, confidence
