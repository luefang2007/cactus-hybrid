"""Hugging Face Transformers adapter with generated-token activation capture."""

from __future__ import annotations

import threading
from pathlib import Path
from queue import Empty
from typing import Any

import numpy as np

from ..config import PROBE_LAYER
from ..contracts import GenerationConfig, LocalResult, Message, RuntimeCapabilities, TokenSink
from ..probe import HandoffProbe
from ..reasoning import ThinkingStreamParser, split_thinking


class TransformersRuntime:
    name = "transformers"
    capabilities = RuntimeCapabilities(live_local_stream=True, native_probe=False)

    def __init__(
        self,
        model_id: str,
        *,
        probe_path: str | Path,
        quantization: str = "auto",
    ) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Transformers is not installed. Run: pip install 'cactus-hybrid-demo[transformers]'"
            ) from exc

        self._torch = torch
        self._probe = HandoffProbe(probe_path)
        self._tokenizer = AutoTokenizer.from_pretrained(model_id)

        model_kwargs: dict[str, Any] = {"device_map": "auto", "torch_dtype": "auto"}
        use_int4 = quantization == "int4" or (quantization == "auto" and torch.cuda.is_available())
        if use_int4:
            if not torch.cuda.is_available():
                raise RuntimeError("Transformers INT4 requires a CUDA device and bitsandbytes")
            try:
                from transformers import BitsAndBytesConfig

                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_quant_type="nf4",
                )
            except ImportError as exc:
                raise RuntimeError(
                    "INT4 requires bitsandbytes. Run: "
                    "pip install 'cactus-hybrid-demo[transformers-int4]'"
                ) from exc

        self._model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
        self._model.eval()
        self._quantization = "INT4" if use_int4 else str(self._model.dtype).removeprefix("torch.")
        self._model_id = model_id

    @property
    def description(self) -> str:
        device = str(self._model.device).upper()
        return f"Gemma-4-E2B-it · {self._quantization} · Transformers/{device}"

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
        from transformers import TextIteratorStreamer

        prompt = self._render_prompt(messages, config.reasoning)
        inputs = self._tokenizer(prompt, return_tensors="pt")
        inputs = {key: value.to(self._model.device) for key, value in inputs.items()}
        prompt_length = int(inputs["input_ids"].shape[-1])
        streamer = TextIteratorStreamer(
            self._tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
            timeout=0.5,
        )
        output: dict[str, Any] = {}
        error: list[BaseException] = []

        def run() -> None:
            try:
                with self._torch.inference_mode():
                    generation = {
                        **inputs,
                        "streamer": streamer,
                        "max_new_tokens": config.max_tokens,
                        "do_sample": config.temperature > 0,
                        "output_hidden_states": True,
                        "return_dict_in_generate": True,
                    }
                    if config.temperature > 0:
                        generation["temperature"] = config.temperature
                    output["value"] = self._model.generate(**generation)
            except BaseException as exc:  # surfaced on the calling thread
                error.append(exc)

        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        parser = ThinkingStreamParser()
        iterator = iter(streamer)
        while True:
            try:
                chunk = next(iterator)
            except Empty:
                if worker.is_alive():
                    continue
                break
            except StopIteration:
                break
            for channel, text in parser.feed(chunk):
                on_token(channel, text)  # type: ignore[arg-type]
        for channel, text in parser.finish():
            on_token(channel, text)  # type: ignore[arg-type]
        worker.join()
        if error:
            raise RuntimeError(f"Transformers generation failed: {error[0]}") from error[0]

        generated = output["value"]
        sequence = generated.sequences[0]
        new_tokens = sequence[prompt_length:]
        if not len(new_tokens):
            raise RuntimeError("Transformers produced no tokens to score")
        raw = self._tokenizer.decode(new_tokens, skip_special_tokens=True)
        thinking, answer = split_thinking(raw)

        hidden_rows = []
        layer_index = PROBE_LAYER + 1  # hidden_states[0] is the embedding output
        if generated.hidden_states is None:
            raise RuntimeError("Transformers did not return hidden states")
        for step in generated.hidden_states:
            if len(step) <= layer_index:
                raise RuntimeError(f"model does not expose probe layer {PROBE_LAYER}")
            hidden_rows.append(step[layer_index][0, -1].float().cpu().numpy())
        if len(hidden_rows) > len(new_tokens):
            hidden_rows = hidden_rows[-len(new_tokens) :]
        if not hidden_rows:
            raise RuntimeError("Transformers returned no generated-token hidden states")
        confidence = 1.0 - self._probe.p_wrong(np.stack(hidden_rows))

        if not answer and thinking and len(new_tokens) >= config.max_tokens:
            answer = "No final answer was produced before the local token limit."
        return LocalResult(
            answer=answer,
            thinking=thinking,
            confidence=confidence,
            finish_reason="length" if len(new_tokens) >= config.max_tokens else "stop",
        )

    def close(self) -> None:
        self._model = None
