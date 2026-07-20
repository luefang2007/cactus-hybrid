"""Shared conversation and handoff orchestration."""

from __future__ import annotations

import getpass

from rich.console import Console

from .contracts import CloudProvider, GenerationConfig, LocalRuntime, Message
from .routing import should_handoff
from .ui import TurnView


class ChatSession:
    def __init__(
        self,
        runtime: LocalRuntime,
        provider: CloudProvider | None,
        *,
        config: GenerationConfig,
        threshold: float,
        history: bool,
        prompt_for_key: bool,
        console: Console | None = None,
    ) -> None:
        self.runtime = runtime
        self.provider = provider
        self.config = config
        self.threshold = threshold
        self.history_enabled = history
        self.prompt_for_key = prompt_for_key
        self.console = console or Console()
        self.messages: list[Message] = []
        self.last_thinking = ""
        self._key_prompted = False

    def run(self) -> None:
        self.console.print(f"Local inference: {self.runtime.description}")
        stream_note = "live" if self.runtime.capabilities.live_local_stream else "buffered"
        self.console.print(
            f"Reasoning: {'on' if self.config.reasoning else 'off'} · "
            f"History: {'on' if self.history_enabled else 'off'} · "
            f"Local stream: {stream_note}"
        )
        self._prompt_for_key_once()
        while True:
            try:
                prompt = self.console.input("[bold]You:[/] ").strip()
            except (EOFError, KeyboardInterrupt):
                self.console.print()
                return
            if not prompt:
                continue
            if prompt.startswith("/"):
                if self._command(prompt):
                    return
                continue
            self._turn(prompt)

    def _turn(self, prompt: str) -> None:
        context = list(self.messages) if self.history_enabled else []
        request: list[Message] = [*context, {"role": "user", "content": prompt}]
        with TurnView(self.console) as view:
            result = self.runtime.generate(request, self.config, view.append_local)
            # Runtime-final normalized text wins over streamed reconstruction.
            if result.answer and not view.answer:
                view.append_local("answer", result.answer)
            if result.thinking and not view.thinking:
                view.append_local("thinking", result.thinking)
            view.finish_local(result.confidence)
            self.last_thinking = result.thinking

            answer = result.answer
            if should_handoff(result.confidence, self.threshold):
                if self._provider_ready():
                    view.begin_handoff()
                    cloud_parts: list[str] = []
                    try:
                        assert self.provider is not None
                        for chunk in self.provider.stream(request):
                            cloud_parts.append(chunk)
                            view.append_cloud(chunk)
                        if cloud_parts:
                            answer = "".join(cloud_parts)
                        else:
                            raise RuntimeError("empty cloud response")
                    except Exception as exc:
                        view.handoff_failed(str(exc))
                else:
                    view.set_status("handoff suggested; no cloud key")

        if self.history_enabled:
            self.messages.extend(
                [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": answer},
                ]
            )

    def _provider_ready(self) -> bool:
        return self.provider is not None and self.provider.has_key()

    def _prompt_for_key_once(self) -> None:
        if (
            self.provider is None
            or self.provider.has_key()
            or not self.prompt_for_key
            or self._key_prompted
        ):
            return
        self._key_prompted = True
        key = getpass.getpass(f"{self.provider.name} API key (hidden; empty keeps local): ")
        self.provider.set_key(key)

    def _command(self, command: str) -> bool:
        name, _, value = command.partition(" ")
        if name in {"/quit", "/exit"}:
            return True
        if name == "/thinking":
            self.console.print(self.last_thinking or "No thinking from the previous turn.")
        elif name == "/history":
            if value in {"on", "off"}:
                self.history_enabled = value == "on"
            else:
                self.history_enabled = not self.history_enabled
            self.console.print(f"History: {'on' if self.history_enabled else 'off'}")
        elif name == "/clear":
            self.messages.clear()
            self.last_thinking = ""
            self.console.print("History cleared.")
        elif name == "/help":
            self.console.print("/thinking · /history [on|off] · /clear · /quit")
        else:
            self.console.print("Unknown command. Use /help.")
        return False
