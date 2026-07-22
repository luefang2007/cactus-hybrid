"""Minimal OpenAI-compatible streaming chat client with confidence extraction."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass

import httpx

from .confidence import TrailerStripper, extract_structured

Message = dict[str, str]
OnDelta = Callable[[str, str], None]  # (channel, text); channel is "answer" or "reasoning"


@dataclass(frozen=True, slots=True)
class Reply:
    answer: str
    reasoning: str
    confidence: float | None
    finish_reason: str | None


class ChatEndpoint:
    """One OpenAI-compatible /v1 endpoint (local engine or cloud provider)."""

    def __init__(
        self,
        base_url: str,
        model: str | None = None,
        api_key: str | None = None,
        timeout: float = 300.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.Client(timeout=timeout, headers=headers, transport=transport)

    def discover_model(self) -> str:
        if self.model:
            return self.model
        response = self._client.get(f"{self.base_url}/models")
        response.raise_for_status()
        data = response.json().get("data") or []
        if not data:
            raise RuntimeError(f"{self.base_url}/models lists no models")
        self.model = data[0]["id"]
        return self.model

    def stream(
        self,
        messages: list[Message],
        on_delta: OnDelta,
        *,
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> Reply:
        payload = {
            "model": self.discover_model(),
            "messages": messages,
            "stream": True,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        stripper = TrailerStripper()
        reasoning_parts: list[str] = []
        answer_parts: list[str] = []
        structured: float | None = None
        finish_reason: str | None = None

        with self._client.stream(
            "POST", f"{self.base_url}/chat/completions", json=payload
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[len("data:") :].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                candidate = extract_structured(chunk)
                if candidate is not None:
                    structured = candidate
                for choice in chunk.get("choices") or []:
                    finish_reason = choice.get("finish_reason") or finish_reason
                    delta = choice.get("delta") or {}
                    thinking = delta.get("reasoning_content") or delta.get("reasoning")
                    if thinking:
                        reasoning_parts.append(thinking)
                        on_delta("reasoning", thinking)
                    content = delta.get("content")
                    if content:
                        safe = stripper.feed(content)
                        if safe:
                            answer_parts.append(safe)
                            on_delta("answer", safe)

        remainder, trailer = stripper.finish()
        if remainder:
            answer_parts.append(remainder)
            on_delta("answer", remainder)
        return Reply(
            answer="".join(answer_parts).strip(),
            reasoning="".join(reasoning_parts).strip(),
            confidence=structured if structured is not None else trailer,
            finish_reason=finish_reason,
        )

    def close(self) -> None:
        self._client.close()
