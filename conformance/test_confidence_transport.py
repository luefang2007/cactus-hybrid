"""Conformance for the two confidence transports (spec/confidence-transport.md)."""

import pytest

from cactus_hybrid.confidence import (
    TrailerStripper,
    extract_structured,
    format_trailer,
    split_trailer,
)


def test_trailer_roundtrip() -> None:
    text = "The clause creates unlimited liability."
    tagged = text + format_trailer(0.7812)
    clean, confidence = split_trailer(tagged)
    assert clean == text
    assert confidence == pytest.approx(0.7812)


def test_trailer_format_is_exact() -> None:
    assert format_trailer(0.5) == "\n[[hybrid:confidence=0.5000]]"
    assert format_trailer(1.0) == "\n[[hybrid:confidence=1.0000]]"
    with pytest.raises(ValueError):
        format_trailer(1.5)


def test_split_without_trailer() -> None:
    clean, confidence = split_trailer("no trailer here")
    assert clean == "no trailer here"
    assert confidence is None


def test_trailer_only_matches_at_end() -> None:
    text = "[[hybrid:confidence=0.1234]] said the docs, then more text"
    clean, confidence = split_trailer(text)
    assert confidence is None
    assert clean == text


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 7, 100])
def test_stripper_never_leaks_trailer(chunk_size: int) -> None:
    body = "Answer with [brackets] and\nnewlines inside."
    payload = body + format_trailer(0.9321)
    stripper = TrailerStripper()
    shown = ""
    for start in range(0, len(payload), chunk_size):
        shown += stripper.feed(payload[start : start + chunk_size])
    remainder, confidence = stripper.finish()
    assert shown + remainder == body
    assert confidence == pytest.approx(0.9321)
    assert "hybrid:confidence" not in shown + remainder


@pytest.mark.parametrize("chunk_size", [1, 5, 64])
def test_stripper_passthrough_without_trailer(chunk_size: int) -> None:
    body = "Plain text, with [one bracket] and a tail that stays visible."
    stripper = TrailerStripper()
    shown = ""
    for start in range(0, len(body), chunk_size):
        shown += stripper.feed(body[start : start + chunk_size])
    remainder, confidence = stripper.finish()
    assert shown + remainder == body
    assert confidence is None


def test_extract_structured_variants() -> None:
    assert extract_structured({"confidence": 0.71}) == pytest.approx(0.71)
    assert extract_structured({"kv_transfer_params": {"confidence": 0.42}}) == pytest.approx(0.42)
    assert extract_structured({"choices": [{"confidence": 0.9}]}) == pytest.approx(0.9)
    assert extract_structured({"choices": [{"delta": {"content": "hi"}}]}) is None
    assert extract_structured({"confidence": "high"}) is None
