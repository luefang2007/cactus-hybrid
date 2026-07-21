"""Pure-torch implementation of the gemma-4-e2b-it-hybrid handoff probe.

This module has NO vllm dependency and is unit-testable on CPU.

Probe contract (see the cactus-hybrid spec):

    input: float32 [T, 1536] hidden states = output of decoder layer index 28
           at the position predicting each generated token
           (row 0 = last prompt position; row t = generated token t's position),
           first 1024 rows only.

    x      = LayerNorm(eps=1e-5) * norm.weight + norm.bias
    p      = relu(x @ proj.weight.T + proj.bias)          # [T, 32]
    s      = p @ attn_query / sqrt(32)                    # [T]
    w      = softmax_T(s)
    pooled = w @ p                                        # [32]
    h      = relu(head.0.weight @ pooled + head.0.bias)   # [128]
    h      = relu(head.2.weight @ h + head.2.bias)        # [64]
    logit  = head.4.weight @ h + head.4.bias              # [1]
    p_wrong = sigmoid(logit)
    confidence = 1 - p_wrong

The parameter names of :class:`HandoffProbe` exactly mirror the npz /
checkpoint keys (``norm.weight``, ``proj.weight``, ``attn_query``,
``head.0.weight``, ...), so the module can be state-dict-loaded directly
from the checkpoint tensors under the ``handoff_probe.`` prefix.
"""

from __future__ import annotations

import math

import torch
from torch import nn

MAX_PROBE_ROWS = 1024
"""The probe scores at most the first 1024 generated-token rows."""

DEFAULT_HIDDEN_SIZE = 1536
DEFAULT_FEATURE_SIZE = 32

PROBE_WEIGHT_PREFIX = "handoff_probe."
"""Prefix under which probe weights live in the HF checkpoint safetensors."""


class HandoffProbe(nn.Module):
    """Handoff probe head. All math is float32 regardless of input dtype.

    The computation is deliberately split into two halves:

    * :meth:`features` — the per-token frontend (LayerNorm + proj + relu).
      It is position- and request-independent, so it can be computed
      incrementally, one flattened batch at a time, and cached per token.
    * :meth:`p_wrong_from_features` — the per-request finalization
      (attention pooling + MLP head), run once per request at finish time.

    ``p_wrong(x) == p_wrong_from_features(features(x))`` exactly.
    """

    def __init__(
        self,
        hidden_size: int = DEFAULT_HIDDEN_SIZE,
        feature_size: int = DEFAULT_FEATURE_SIZE,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size, eps=1e-5)
        self.proj = nn.Linear(hidden_size, feature_size)
        self.attn_query = nn.Parameter(torch.zeros(feature_size))
        self.head = nn.Sequential(
            nn.Linear(feature_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        # Probe math is float32 even when the surrounding model is bf16
        # (vLLM constructs models under set_default_torch_dtype).
        self.float()
        # Inference-only module.
        self.requires_grad_(False)

    @property
    def hidden_size(self) -> int:
        return self.norm.normalized_shape[0]

    @property
    def feature_size(self) -> int:
        return self.proj.out_features

    def features(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Per-token frontend: [T, hidden] (any float dtype) -> float32 [T, 32]."""
        x = hidden_states.to(torch.float32)
        x = self.norm(x)
        return torch.relu(self.proj(x))

    def p_wrong_from_features(self, features: torch.Tensor) -> torch.Tensor:
        """Per-request finalization: float32 [T, 32] -> scalar p_wrong tensor."""
        p = features.to(torch.float32)[:MAX_PROBE_ROWS]
        if p.ndim != 2 or p.shape[0] == 0:
            raise ValueError(f"expected non-empty [T, {self.feature_size}] features, got {tuple(p.shape)}")
        scores = p @ self.attn_query / math.sqrt(p.shape[-1])
        weights = torch.softmax(scores, dim=0)
        pooled = weights @ p
        logit = self.head(pooled)
        return torch.sigmoid(logit).reshape(())

    def p_wrong(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """[T, hidden] -> scalar p_wrong tensor. Rows past 1024 are ignored."""
        return self.p_wrong_from_features(self.features(hidden_states[:MAX_PROBE_ROWS]))

    def confidence(self, hidden_states: torch.Tensor) -> float:
        return 1.0 - float(self.p_wrong(hidden_states))

    @classmethod
    def from_npz(cls, path: str) -> "HandoffProbe":
        """Build a probe from the released npz checkpoint (numpy keys ==
        this module's ``state_dict`` keys)."""
        import numpy as np

        with np.load(path) as data:
            state = {k: torch.from_numpy(np.asarray(data[k])).float() for k in data.files}
        hidden_size = state["norm.weight"].shape[0]
        feature_size = state["proj.weight"].shape[0]
        probe = cls(hidden_size=hidden_size, feature_size=feature_size)
        probe.load_state_dict(state, strict=True)
        return probe
