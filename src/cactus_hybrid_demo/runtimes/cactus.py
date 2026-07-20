"""Cactus adapter. Probe scoring stays inside the Cactus engine."""

from __future__ import annotations

from pathlib import Path

from ..contracts import GenerationConfig, LocalResult, Message, RuntimeCapabilities, TokenSink
from ..probe import ensure_native_probe


class CactusRuntime:
    name = "cactus"
    capabilities = RuntimeCapabilities(live_local_stream=False, native_probe=True)

    def __init__(
        self,
        model_id: str,
        *,
        model_path: str | None = None,
        bits: int = 4,
        device_backend: str | None = None,
    ) -> None:
        try:
            from cactus import (
                cactus_destroy,
                cactus_init,
                cactus_set_backend,
                ensure_model,
                get_bundle_dir,
            )
        except ImportError as exc:
            raise RuntimeError(
                "Cactus is not installed. Run: pip install 'cactus-hybrid-demo[cactus]'"
            ) from exc

        if device_backend and cactus_set_backend(device_backend) != 0:
            raise RuntimeError(f"Cactus backend {device_backend!r} is unavailable")

        bundle = (
            Path(model_path).expanduser() if model_path else get_bundle_dir(model_id, bits=bits)
        )
        if not bundle.exists():
            if bits != 4:
                raise RuntimeError(
                    f"No local CQ{bits} bundle exists at {bundle}. Download that variant "
                    "with the Cactus CLI or pass --model-path."
                )
            bundle = Path(ensure_model(model_id))
        ensure_native_probe(bundle)

        self._complete = __import__("cactus", fromlist=["cactus_complete"]).cactus_complete
        self._destroy = cactus_destroy
        self._handle = cactus_init(str(bundle))
        self._bundle = bundle
        self._device_backend = device_backend or "auto"
        self._bits = bits

    @property
    def description(self) -> str:
        return f"Gemma-4-E2B-it · CQ{self._bits} · Cactus/{self._device_backend}"

    def generate(
        self,
        messages: list[Message],
        config: GenerationConfig,
        on_token: TokenSink,
    ) -> LocalResult:
        # In Cactus 2.0.1 the native probe is coupled to the handoff path. A zero
        # internal threshold enables probe scoring without triggering Cactus cloud;
        # the demo applies its own user-facing threshold and provider afterward.
        options = {
            "auto_handoff": True,
            "confidence_threshold": 0.0,
            "enable_thinking_if_supported": config.reasoning,
            "max_tokens": config.max_tokens,
            "temperature": config.temperature,
            "telemetry_enabled": False,
        }
        result = self._complete(self._handle, messages, options=options)
        confidence = result.get("confidence")
        if confidence is None:
            raise RuntimeError("Cactus did not return probe confidence")

        thinking = str(result.get("thinking") or "").strip()
        answer = str(result.get("response") or "").strip()
        if thinking:
            on_token("thinking", thinking)
        if answer:
            on_token("answer", answer)
        return LocalResult(
            answer=answer,
            thinking=thinking,
            confidence=float(confidence),
            finish_reason=(
                "length" if int(result.get("decode_tokens", 0)) >= config.max_tokens else "stop"
            ),
        )

    def close(self) -> None:
        if self._handle:
            self._destroy(self._handle)
            self._handle = None
