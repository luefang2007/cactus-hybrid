"""Hybrid chat loop: stream locally, escalate to cloud below the threshold."""

from __future__ import annotations

from rich.console import Console

from .client import ChatEndpoint, Message
from .routing import should_handoff
from .ui import TurnView


def run_turn(
    local: ChatEndpoint,
    cloud: ChatEndpoint | None,
    history: list[Message],
    prompt: str,
    threshold: float,
    console: Console,
) -> None:
    messages = [*history, {"role": "user", "content": prompt}]
    view = TurnView(console)
    try:
        reply = local.stream(messages, view.local_delta)
        handoff = (
            reply.confidence is not None
            and should_handoff(reply.confidence, threshold)
            and cloud is not None
        )
        view.verdict(reply.confidence, handoff)
        final_answer = reply.answer
        if handoff and cloud is not None:
            cloud_reply = cloud.stream(messages, view.cloud_delta)
            final_answer = cloud_reply.answer
    finally:
        view.done()
    history.append({"role": "user", "content": prompt})
    history.append({"role": "assistant", "content": final_answer})


def run_chat(
    local: ChatEndpoint,
    cloud: ChatEndpoint | None,
    threshold: float,
    prompt: str | None = None,
) -> None:
    console = Console()
    model = local.discover_model()
    console.print(f"[bold]gemma-4-e2b-it-hybrid demo[/] · {local.base_url} · {model}")
    if cloud is None:
        console.print("[yellow]No cloud key configured — running local-only.[/]")
    history: list[Message] = []
    if prompt is not None:
        run_turn(local, cloud, history, prompt, threshold, console)
        return
    while True:
        try:
            line = console.input("[bold]You:[/] ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line or line.lower() in {"exit", "quit"}:
            break
        run_turn(local, cloud, history, line, threshold, console)
