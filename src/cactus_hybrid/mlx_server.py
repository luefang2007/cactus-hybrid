"""``mlx_lm.server`` with the hybrid model's confidence on the response.

The Hugging Face ``model_file`` implementation computes the handoff probe and
exposes it as ``model.last_confidence``.  Stock ``mlx_lm.server`` does not copy
model-specific metadata into its OpenAI-compatible response, so this module
adds that final serialization step while delegating the CLI, flags, and HTTP
behavior to MLX-LM.  It adds exactly one thing to the wire format: a top-level
``"confidence"`` float on the completion response (on the final SSE chunk when
streaming).

This file is self-contained — it imports only the standard library and
``mlx_lm``.  Run it from a clone as ``cactus-mlx-server``, or copy this one
file into your own project and run it directly:

    pip install 'mlx-lm>=0.31.3,<0.32'
    python mlx_server.py --model Cactus-Compute/gemma-4-e2b-it-hybrid-mlx

Probe capture in the released model is generation-global, not request-scoped.
For correctness, probe-enabled models are therefore served without MLX-LM's
request batching and completion requests are serialized.  This can be relaxed
once MLX-LM provides request identifiers to model generation hooks.
"""

from __future__ import annotations

import logging
import math
import threading
from typing import Any


def _is_probe_model(model: Any) -> bool:
    return callable(getattr(model, "reset_probe", None)) and callable(
        getattr(model, "confidence", None)
    )


def _read_confidence(model: Any) -> float | None:
    if not _is_probe_model(model):
        return None
    try:
        value = model.last_confidence
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        logging.debug("Handoff probe scoring failed: %s", exc)
        return None
    logging.debug("Handoff probe produced confidence=%r", value)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        return None
    return value


def build_server_types(mlx_server):
    """Build probe-aware subclasses for the installed MLX-LM server module."""

    class ConfidenceModelProvider(mlx_server.ModelProvider):
        def _load(self, model_path, adapter_path=None, draft_model_path=None):
            super()._load(model_path, adapter_path, draft_model_path)
            if not _is_probe_model(self.model):
                return
            if self.draft_model is not None:
                raise ValueError(
                    "Speculative decoding is not supported by the handoff probe"
                )
            # The model currently owns one capture buffer. Batch generation
            # would mix rows belonging to different requests.
            self.is_batchable = False

    class ConfidenceResponseGenerator(mlx_server.ResponseGenerator):
        # A plain Python float written by the generation thread and read by
        # the serialized HTTP handler.
        final_confidence = None

        def _serve_single(self, request):
            rqueue, completion_request, args = request
            model = self.model_provider.model
            self.final_confidence = None
            if not _is_probe_model(model):
                return super()._serve_single(request)

            model.reset_probe()
            owner = self

            class ScoringQueue:
                """Score on MLX-LM's generation thread before its final sentinel."""

                def put(self, item):
                    if item is None:
                        owner.final_confidence = _read_confidence(model)
                    rqueue.put(item)

            return super()._serve_single((ScoringQueue(), completion_request, args))

    class ConfidenceAPIHandler(mlx_server.APIHandler):
        # BaseHTTPRequestHandler creates one handler per connection. The lock
        # must therefore live on the class and cover reset through scoring.
        _probe_request_lock = threading.Lock()

        def handle_completion(self, request, stop_words):
            with self._probe_request_lock:
                return super().handle_completion(request, stop_words)

        def generate_response(self, text, finish_reason, *args, **kwargs):
            response = super().generate_response(
                text, finish_reason, *args, **kwargs
            )
            # Intermediate streaming chunks must not expose a stale or partial
            # score. The final chunk and non-stream response have a reason.
            if finish_reason is not None:
                model = self.response_generator.model_provider.model
                confidence = (
                    self.response_generator.final_confidence
                    if _is_probe_model(model)
                    else None
                )
                logging.debug("Final response confidence=%r", confidence)
                if confidence is not None:
                    response["confidence"] = confidence
            return response

    return ConfidenceModelProvider, ConfidenceResponseGenerator, ConfidenceAPIHandler


# The mlx_lm.server internals this integration hooks. Checked up front so an
# incompatible MLX-LM release fails with an actionable message instead of a
# mid-request AttributeError.
_REQUIRED_SERVER_ATTRS = (
    "ModelProvider",
    "ResponseGenerator",
    "APIHandler",
    "_run_http_server",
    "main",
)


def main() -> int:
    try:
        from mlx_lm import server as mlx_server
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise SystemExit(
            "mlx-lm is required: pip install 'mlx-lm>=0.31.3,<0.32'"
        ) from exc

    missing = [a for a in _REQUIRED_SERVER_ATTRS if not hasattr(mlx_server, a)]
    if missing:
        raise SystemExit(
            "This installed mlx-lm's server module lacks "
            f"{', '.join(missing)}; supported range is >=0.31.3,<0.32. "
            "Pin mlx-lm accordingly or update cactus-mlx-server."
        )

    provider_type, response_generator_type, handler_type = build_server_types(mlx_server)
    original_provider = mlx_server.ModelProvider
    original_response_generator = mlx_server.ResponseGenerator
    original_http_server = mlx_server._run_http_server

    def run_http_server_with_confidence(
        host, port, response_generator, *args, **kwargs
    ):
        kwargs["handler_class"] = handler_type
        return original_http_server(host, port, response_generator, *args, **kwargs)

    # Reuse MLX-LM's complete argument parser instead of maintaining a second
    # CLI. MLX-LM 0.31.x accepts a handler_class in run() but does not forward
    # it, so patch the internal HTTP construction point as well as the provider.
    mlx_server.ModelProvider = provider_type
    mlx_server.ResponseGenerator = response_generator_type
    mlx_server._run_http_server = run_http_server_with_confidence
    try:
        result = mlx_server.main()
    finally:
        mlx_server.ModelProvider = original_provider
        mlx_server.ResponseGenerator = original_response_generator
        mlx_server._run_http_server = original_http_server
    return 0 if result is None else int(result)


if __name__ == "__main__":
    raise SystemExit(main())
