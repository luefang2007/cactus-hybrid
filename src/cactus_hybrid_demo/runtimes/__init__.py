"""Runtime selection and lazy adapter construction."""

from __future__ import annotations

import platform
from dataclasses import dataclass
from pathlib import Path

from ..contracts import LocalRuntime


@dataclass(frozen=True, slots=True)
class RuntimeChoice:
    runtime: str
    device_backend: str | None = None


def auto_candidates() -> list[RuntimeChoice]:
    system = platform.system()
    machine = platform.machine().lower()
    arm = machine in {"arm64", "aarch64"}
    if system == "Darwin" and arm:
        return [
            RuntimeChoice("cactus", "metal"),
            RuntimeChoice("mlx"),
            RuntimeChoice("transformers"),
        ]
    if arm:
        return [RuntimeChoice("cactus"), RuntimeChoice("transformers")]
    return [RuntimeChoice("transformers")]


def create_runtime(
    choice: RuntimeChoice,
    *,
    model_id: str,
    model_path: str | None,
    mlx_model: str | None,
    probe_path: str | Path,
    bits: int,
    quantization: str,
) -> LocalRuntime:
    if choice.runtime == "cactus":
        from .cactus import CactusRuntime

        return CactusRuntime(
            model_id,
            model_path=model_path,
            bits=bits,
            device_backend=choice.device_backend,
        )
    if choice.runtime == "mlx":
        from .mlx import MLXRuntime

        if not mlx_model:
            raise RuntimeError("MLX requires --mlx-model pointing to converted MLX weights")
        return MLXRuntime(mlx_model, probe_path=probe_path)
    if choice.runtime == "transformers":
        from .transformers import TransformersRuntime

        return TransformersRuntime(model_id, probe_path=probe_path, quantization=quantization)
    raise ValueError(f"unknown runtime: {choice.runtime}")
