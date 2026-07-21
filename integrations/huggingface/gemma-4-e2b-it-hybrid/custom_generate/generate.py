"""Hub ``custom_generate`` override for Cactus-Compute/gemma-4-e2b-it-hybrid.

Runs the stock decode loop, scores the generation with the handoff probe, and
transports ``confidence = 1 - p_wrong`` in-band: the assistant text gains a
final line ``\\n[[hybrid:confidence=0.7812]]`` (exactly 4 decimals, ASCII).

Return contract:

- default: a plain ``sequences`` tensor — required by ``transformers serve``,
  which slices ``sequences[0, input_len:]`` on the raw return. The trailer's
  token ids are appended to the returned sequences, and, when a ``streamer``
  is passed, the trailer is also pushed through it, so serve emits the trailer
  in both streaming and non-streaming modes.
- ``return_confidence=True``: a ``GenerateWithConfidenceOutput`` with clean
  sequences (no trailer) and the raw ``confidence`` float.
- ``emit_trailer=False``: suppress the in-band trailer (Python API opt-out).

Generations the probe contract does not cover (batch > 1, beam search,
assisted decoding) fall back to the stock behavior: no trailer, confidence
``None``.
"""

from dataclasses import dataclass
from typing import Any, Optional

import torch

TRAILER_TEMPLATE = "\n[[hybrid:confidence={confidence:.4f}]]"


@dataclass
class GenerateWithConfidenceOutput:
    """Rich result for ``generate(..., return_confidence=True)``."""

    sequences: torch.LongTensor
    confidence: Optional[float]
    trailer_text: Optional[str]
    generate_output: Any  # the raw return of the stock `generate`


class _DeferredEndStreamer:
    """Forwards ``put`` but swallows ``end`` so the trailer can be pushed
    through the real streamer after the stock decode loop finishes."""

    def __init__(self, inner):
        self._inner = inner

    def put(self, value):
        self._inner.put(value)

    def end(self):
        pass


def _resolve_tokenizer(model, kwargs):
    """Best-effort tokenizer for encoding the trailer. Never raises."""
    tok = kwargs.get("tokenizer")
    if tok is None:
        tok = getattr(model, "_hybrid_trailer_tokenizer", None)
    if tok is None:
        try:
            from transformers import AutoTokenizer

            name_or_path = getattr(model.config, "_name_or_path", "") or ""
            if name_or_path:
                tok = AutoTokenizer.from_pretrained(name_or_path)
                model._hybrid_trailer_tokenizer = tok
        except Exception:
            return None
    # Unwrap processors down to the underlying tokenizer.
    inner = getattr(tok, "tokenizer", None)
    if inner is not None and hasattr(inner, "encode"):
        tok = inner
    return tok


def _encode_trailer(tokenizer, text):
    """Encode the trailer to token ids. Returns [] when encoding fails."""
    if tokenizer is None:
        return []
    try:
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    except Exception:
        try:
            ids = tokenizer.encode(text, add_special_tokens=False)
        except Exception:
            return []
    if ids and isinstance(ids[0], list):  # batched encoding shape
        ids = ids[0]
    return [int(i) for i in ids]


def generate(*args, model=None, **kwargs):
    """Stock generation + handoff-probe confidence with an in-band trailer."""
    if model is None:
        raise TypeError("custom generate requires the `model` keyword argument")
    if args:
        if len(args) > 1:
            raise TypeError(
                "gemma-4-e2b-it-hybrid generate accepts at most one positional argument (`inputs`); "
                "pass everything else as keyword arguments"
            )
        if kwargs.get("inputs") is not None:
            raise TypeError("got `inputs` both positionally and as a keyword argument")
        kwargs["inputs"] = args[0]

    return_confidence = bool(kwargs.pop("return_confidence", False))
    emit_trailer = bool(kwargs.pop("emit_trailer", True))
    streamer = kwargs.pop("streamer", None)

    # The class attribute is the stock GenerationMixin.generate; the instance
    # attribute is this function (installed by `from_pretrained`), so calling
    # through the class avoids recursion.
    stock_generate = type(model).generate

    scorable = kwargs.get("assistant_model") is None and hasattr(model, "probe_capture")
    wrapped_streamer = _DeferredEndStreamer(streamer) if streamer is not None else None

    try:
        if scorable:
            with model.probe_capture() as rows:
                output = stock_generate(model, streamer=wrapped_streamer, **kwargs)
            confidence = model.confidence_from_rows(rows)
        else:
            output = stock_generate(model, streamer=wrapped_streamer, **kwargs)
            confidence = None
    except BaseException:
        if streamer is not None:
            try:
                streamer.end()
            except Exception:
                pass
        raise

    sequences = output if isinstance(output, torch.Tensor) else getattr(output, "sequences", None)

    if return_confidence:
        if streamer is not None:
            streamer.end()
        trailer_text = (
            TRAILER_TEMPLATE.format(confidence=confidence) if confidence is not None else None
        )
        return GenerateWithConfidenceOutput(
            sequences=sequences,
            confidence=confidence,
            trailer_text=trailer_text,
            generate_output=output,
        )

    trailer_ids: list = []
    if (
        emit_trailer
        and confidence is not None
        and sequences is not None
        and sequences.ndim == 2
        and sequences.shape[0] == 1
    ):
        trailer_text = TRAILER_TEMPLATE.format(confidence=confidence)
        trailer_ids = _encode_trailer(_resolve_tokenizer(model, kwargs), trailer_text)

    if trailer_ids:
        trailer_tensor = torch.tensor(
            [trailer_ids], dtype=sequences.dtype, device=sequences.device
        )
        new_sequences = torch.cat([sequences, trailer_tensor], dim=1)
        if isinstance(output, torch.Tensor):
            output = new_sequences
        else:
            try:
                output.sequences = new_sequences
            except Exception:
                pass
        if streamer is not None:
            streamer.put(trailer_tensor[0].cpu())

    if streamer is not None:
        streamer.end()
    return output
