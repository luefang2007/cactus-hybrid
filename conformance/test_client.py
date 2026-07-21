"""End-to-end client behavior against mocked engines for every transport."""

import json

import httpx
import pytest

from cactus_hybrid.client import ChatEndpoint


def sse(chunks: list[dict]) -> bytes:
    lines = [f"data: {json.dumps(chunk)}\n\n" for chunk in chunks]
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode()


def engine(chunks: list[dict], model: str = "gemma-4-e2b-it-hybrid") -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": model}]})
        return httpx.Response(
            200, content=sse(chunks), headers={"content-type": "text/event-stream"}
        )

    return httpx.MockTransport(handler)


def delta(content: str | None = None, **extra) -> dict:
    choice = {"delta": {"content": content} if content is not None else {}}
    choice.update(extra)
    return {"choices": [choice]}


def collect(endpoint: ChatEndpoint):
    seen: list[tuple[str, str]] = []
    messages = [{"role": "user", "content": "hi"}]
    reply = endpoint.stream(messages, lambda ch, tx: seen.append((ch, tx)))
    return reply, seen


def test_structured_confidence_on_final_chunk() -> None:
    chunks = [
        delta("The clause "),
        delta("is risky."),
        {"choices": [{"delta": {}, "finish_reason": "stop"}], "confidence": 0.78},
    ]
    endpoint = ChatEndpoint("http://mock/v1", transport=engine(chunks))
    reply, seen = collect(endpoint)
    assert reply.answer == "The clause is risky."
    assert reply.confidence == pytest.approx(0.78)
    assert reply.finish_reason == "stop"
    assert "".join(tx for ch, tx in seen if ch == "answer") == "The clause is risky."


def test_kv_transfer_params_confidence() -> None:
    chunks = [delta("ok"), {"choices": [], "kv_transfer_params": {"confidence": 0.41}}]
    endpoint = ChatEndpoint("http://mock/v1", transport=engine(chunks))
    reply, _ = collect(endpoint)
    assert reply.confidence == pytest.approx(0.41)


def test_inband_trailer_stripped_and_parsed() -> None:
    chunks = [
        delta("Short answer."),
        delta("\n[[hybrid:conf"),
        delta("idence=0.9321]]"),
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
    ]
    endpoint = ChatEndpoint("http://mock/v1", transport=engine(chunks))
    reply, seen = collect(endpoint)
    assert reply.answer == "Short answer."
    assert reply.confidence == pytest.approx(0.9321)
    assert "hybrid:confidence" not in "".join(tx for _, tx in seen)


def test_plain_engine_has_no_signal() -> None:
    chunks = [delta("Just text."), {"choices": [{"delta": {}, "finish_reason": "stop"}]}]
    endpoint = ChatEndpoint("http://mock/v1", transport=engine(chunks))
    reply, _ = collect(endpoint)
    assert reply.confidence is None


def test_reasoning_channel() -> None:
    chunks = [
        {"choices": [{"delta": {"reasoning_content": "let me think"}}]},
        delta("Answer."),
    ]
    endpoint = ChatEndpoint("http://mock/v1", transport=engine(chunks))
    reply, seen = collect(endpoint)
    assert reply.reasoning == "let me think"
    assert ("reasoning", "let me think") in seen


def test_model_discovery() -> None:
    endpoint = ChatEndpoint("http://mock/v1", transport=engine([], model="gemma-4-e2b-it-hybrid-q4"))
    assert endpoint.discover_model() == "gemma-4-e2b-it-hybrid-q4"
