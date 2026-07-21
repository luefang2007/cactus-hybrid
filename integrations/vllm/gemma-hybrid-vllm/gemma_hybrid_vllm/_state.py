"""Process-local handoff between the model (worker side) and the
scheduler-side connector.

With the default single-GPU deployment (``UniProcExecutor``), the vLLM V1
scheduler and the GPU worker live in the same EngineCore process, so a
module-level registry is a reliable channel from the model's forward pass
to the scheduler-side KV connector.

With multi-process executors (TP > 1, Ray, ...), the scheduler process
cannot see the worker's registry; the connector then degrades gracefully
and reports ``confidence: null``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

    from .probe import HandoffProbe


@dataclass
class ProbeRuntimeState:
    """Everything the scheduler-side connector needs at request finish."""

    probe: "HandoffProbe"
    """The loaded probe module (weights come from the model checkpoint)."""

    slot_layer_name: str
    """Name of the attention layer whose slot_mapping / KV-cache group the
    probe feature cache is keyed by (a non-KV-shared full-attention layer)."""

    cache: "torch.Tensor | None" = None
    """float32 [num_slots, feature_size] paged probe-feature cache, indexed
    by the same slot ids as ``slot_layer_name``'s KV cache."""


_STATE: ProbeRuntimeState | None = None


def publish_probe(probe: "HandoffProbe", slot_layer_name: str) -> None:
    global _STATE
    _STATE = ProbeRuntimeState(probe=probe, slot_layer_name=slot_layer_name)


def publish_cache(cache: "torch.Tensor") -> None:
    if _STATE is not None:
        _STATE.cache = cache


def get() -> ProbeRuntimeState | None:
    return _STATE
