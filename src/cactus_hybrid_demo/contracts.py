"""Small, runtime-neutral contracts used by the demo."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Literal, Protocol, TypedDict


class Message(TypedDict):
    role: Literal["system", "user", "assistant"]
    content: str


Channel = Literal["thinking", "answer"]
TokenSink = Callable[[Channel, str], None]


@dataclass(frozen=True, slots=True)
class GenerationConfig:
    max_tokens: int = 4096
    temperature: float = 0.0
    reasoning: bool = True


@dataclass(frozen=True, slots=True)
class RuntimeCapabilities:
    live_local_stream: bool
    native_probe: bool
    reasoning: bool = True
    history: bool = True


@dataclass(frozen=True, slots=True)
class LocalResult:
    answer: str
    thinking: str
    confidence: float
    finish_reason: str = "stop"


class LocalRuntime(Protocol):
    name: str
    capabilities: RuntimeCapabilities

    @property
    def description(self) -> str: ...

    def generate(
        self,
        messages: list[Message],
        config: GenerationConfig,
        on_token: TokenSink,
    ) -> LocalResult: ...

    def close(self) -> None: ...


class CloudProvider(Protocol):
    name: str

    def has_key(self) -> bool: ...

    def set_key(self, key: str) -> None: ...

    def stream(self, messages: list[Message]) -> Iterable[str]: ...
