"""Optional MLX adapter. It captures layer output without changing MLX generation."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..config import PROBE_LAYER
from ..contracts import GenerationConfig, LocalResult, Message, RuntimeCapabilities, TokenSink
from ..probe import HandoffProbe
from ..reasoning import ThinkingStreamParser, split_thinking


class MLXRuntime:
    name = "mlx"
    capabilities = RuntimeCapabilities(live_local_stream=True, native_probe=False)

    def __init__(self, model_id: str, *, probe_path: str | Path) -> None:
        try:
            import mlx.core as mx
            import mlx.nn as nn
            from mlx_lm import load
        except ImportError as exc:
            raise RuntimeError(
                "MLX is not installed. Run: pip install 'cactus-hybrid-demo[mlx]'"
            ) from exc

        self._mx = mx
        self._nn = nn
        self._model, self._tokenizer = load(model_id)
        self._probe = HandoffProbe(probe_path)
        self._model_id = model_id

    @property
    def description(self) -> str:
        return "Gemma-4-E2B-it · MLX weights · MLX/Metal"

    def _render_prompt(self, messages: list[Message], reasoning: bool) -> str:
        kwargs = {"tokenize": False, "add_generation_prompt": True}
        try:
            return self._tokenizer.apply_chat_template(
                messages, enable_thinking=reasoning, **kwargs
            )
        except TypeError:
            return self._tokenizer.apply_chat_template(messages, **kwargs)

    def generate(
        self,
        messages: list[Message],
        config: GenerationConfig,
        on_token: TokenSink,
    ) -> LocalResult:
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler

        mx = self._mx
        nn = self._nn
        captured: list[object] = []
        original = self._model.layers[PROBE_LAYER]

        class CaptureLayer(nn.Module):
            def __init__(self, inner) -> None:
                super().__init__()
                self.inner = inner
                self.latest = None

            def __call__(self, *args, **kwargs):
                output = self.inner(*args, **kwargs)
                self.latest = output[0][0, -1]
                return output

        capture = CaptureLayer(original)
        self._model.layers[PROBE_LAYER] = capture
        parser = ThinkingStreamParser()
        raw_parts: list[str] = []
        token_ids: list[int] = []
        finish_reason = "stop"
        try:
            prompt = self._render_prompt(messages, config.reasoning)
            sampler = make_sampler(temp=config.temperature)
            for response in stream_generate(
                self._model,
                self._tokenizer,
                prompt,
                max_tokens=config.max_tokens,
                sampler=sampler,
            ):
                raw_parts.append(response.text)
                token_ids.append(int(response.token))
                if capture.latest is not None:
                    mx.eval(capture.latest)
                    captured.append(np.asarray(capture.latest, dtype=np.float32))
                for channel, text in parser.feed(response.text):
                    on_token(channel, text)  # type: ignore[arg-type]
                if response.finish_reason:
                    finish_reason = response.finish_reason
            for channel, text in parser.finish():
                on_token(channel, text)  # type: ignore[arg-type]
        finally:
            self._model.layers[PROBE_LAYER] = original

        if not captured:
            raise RuntimeError("MLX did not expose generated-token hidden states")
        # One layer call is captured per yielded token. Trim defensively if MLX's
        # prefetch strategy changes between compatible releases.
        hidden = np.stack(captured[-len(token_ids) :])
        confidence = 1.0 - self._probe.p_wrong(hidden)
        thinking, answer = split_thinking("".join(raw_parts))
        if not answer and thinking and finish_reason == "length":
            answer = "No final answer was produced before the local token limit."
        return LocalResult(answer, thinking, confidence, finish_reason)

    def close(self) -> None:
        self._model = None
