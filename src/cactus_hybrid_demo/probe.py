"""Runtime-independent NumPy implementation of the released handoff probe."""

from __future__ import annotations

from pathlib import Path
from shutil import copy2

import numpy as np


class HandoffProbe:
    """Score generated-token hidden states and return ``p_wrong``."""

    def __init__(self, checkpoint: str | Path) -> None:
        with np.load(checkpoint) as state:
            self._state = {key: state[key].astype(np.float32) for key in state.files}
        required = {
            "attn_query",
            "norm.weight",
            "norm.bias",
            "proj.weight",
            "proj.bias",
            "head.0.weight",
            "head.0.bias",
            "head.2.weight",
            "head.2.bias",
            "head.4.weight",
            "head.4.bias",
        }
        missing = required.difference(self._state)
        if missing:
            raise ValueError(f"probe checkpoint is missing: {', '.join(sorted(missing))}")

    @property
    def feature_size(self) -> int:
        return int(self._state["norm.weight"].shape[0])

    def p_wrong(self, hidden_states: np.ndarray) -> float:
        x = np.asarray(hidden_states, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != self.feature_size:
            raise ValueError(
                f"expected hidden states shaped [tokens, {self.feature_size}], got {x.shape}"
            )
        if not len(x):
            raise ValueError("cannot score an empty generation")
        x = x[:1024]

        mean = x.mean(axis=-1, keepdims=True)
        variance = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
        x = (x - mean) / np.sqrt(variance + 1e-5)
        x = x * self._state["norm.weight"] + self._state["norm.bias"]

        projected = np.maximum(
            x @ self._state["proj.weight"].T + self._state["proj.bias"],
            0.0,
        )
        scores = projected @ self._state["attn_query"] / np.sqrt(projected.shape[-1])
        scores -= scores.max()
        weights = np.exp(scores)
        weights /= weights.sum()
        pooled = weights @ projected

        hidden = np.maximum(
            self._state["head.0.weight"] @ pooled + self._state["head.0.bias"],
            0.0,
        )
        hidden = np.maximum(
            self._state["head.2.weight"] @ hidden + self._state["head.2.bias"],
            0.0,
        )
        logit = float((self._state["head.4.weight"] @ hidden + self._state["head.4.bias"]).item())
        if logit >= 0:
            return float(1.0 / (1.0 + np.exp(-logit)))
        exp_logit = np.exp(logit)
        return float(exp_logit / (1.0 + exp_logit))


def default_probe_path() -> Path:
    return Path(__file__).resolve().parent / "assets" / "gemma_e2b_probe.npz"


def ensure_native_probe(bundle: str | Path) -> Path:
    """Install the packaged native probe into a Cactus model bundle if needed."""
    bundle = Path(bundle)
    target = bundle / "handoff_probe.bin"
    if target.exists():
        return target

    assets = Path(__file__).resolve().parent / "assets"
    source = assets / target.name
    if not source.exists():
        raise RuntimeError("the installed demo package is missing handoff_probe.bin")
    try:
        copy2(source, target)
        metadata = assets / "handoff_probe.json"
        if metadata.exists():
            copy2(metadata, bundle / metadata.name)
    except OSError as exc:
        raise RuntimeError(f"could not install the probe into {bundle}: {exc}") from exc
    return target
