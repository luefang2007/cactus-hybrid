"""One streaming adapter for OpenRouter and OpenAI-compatible providers."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator

import httpx

from ..contracts import Message


class OpenAICompatibleProvider:
    def __init__(
        self,
        *,
        name: str,
        base_url: str,
        model: str,
        key_env: str,
        api_key: str | None = None,
        headers: dict[str, str] | None = None,
        timeout: float = 120.0,
    ) -> None:
        self.name = name
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._key_env = key_env
        self._key = api_key or os.getenv(key_env, "")
        self._headers = headers or {}
        self._timeout = timeout

    @property
    def key_env(self) -> str:
        return self._key_env

    def has_key(self) -> bool:
        return bool(self._key)

    def set_key(self, key: str) -> None:
        self._key = key.strip()

    def stream(self, messages: list[Message]) -> Iterator[str]:
        if not self._key:
            raise RuntimeError(f"missing {self._key_env}")
        headers = {
            "Authorization": f"Bearer {self._key}",
            "Content-Type": "application/json",
            **self._headers,
        }
        payload = {"model": self._model, "messages": messages, "stream": True}
        url = f"{self._base_url}/chat/completions"
        with (
            httpx.Client(timeout=self._timeout) as client,
            client.stream("POST", url, headers=headers, json=payload) as response,
        ):
            response.raise_for_status()
            for line in response.iter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if not data or data == "[DONE]":
                    continue
                event = json.loads(data)
                choices = event.get("choices") or []
                if not choices:
                    continue
                text = choices[0].get("delta", {}).get("content")
                if text:
                    yield text


def openrouter_provider(model: str, api_key: str | None = None) -> OpenAICompatibleProvider:
    return OpenAICompatibleProvider(
        name="OpenRouter",
        base_url="https://openrouter.ai/api/v1",
        model=model,
        key_env="OPENROUTER_API_KEY",
        api_key=api_key,
        headers={
            "HTTP-Referer": "https://github.com/cactus-compute/cactus-hybrid-demo",
            "X-Title": "Cactus Hybrid Demo",
        },
    )
