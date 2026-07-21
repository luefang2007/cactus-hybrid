#!/usr/bin/env python3
"""Assemble a local Hugging Face repo directory for Cactus-Compute/gemma-4-e2b-it-hybrid.

Takes a base ``google/gemma-4-E2B-it`` checkpoint (local path or HF id), merges
the handoff-probe ``.npz`` into the safetensors as ``handoff_probe.*`` tensors,
writes ``config.json`` from ``gemma-4-e2b-it-hybrid/config.json.template`` merged with the
base config, and copies the remote-code files, ``custom_generate/`` and the
tokenizer/chat-template files.

Example:
    python build_repo.py --base /path/to/gemma-4-E2B-it --out /path/to/repo

Pushing to the Hub is opt-in (``--push <repo_id>``) and requires the HF_TOKEN
environment variable; nothing is uploaded otherwise.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE_DIR = HERE / "gemma-4-e2b-it-hybrid"
REPO_ROOT = HERE.parents[1]

# The probe checkpoint may live in either package layout; check both.
PROBE_CANDIDATES = (
    REPO_ROOT / "src" / "cactus_hybrid" / "assets" / "gemma_e2b_probe.npz",
    REPO_ROOT / "src" / "cactus_hybrid_demo" / "assets" / "gemma_e2b_probe.npz",
)

CODE_FILES = (
    "configuration_gemma_4_e2b_it_hybrid.py",
    "modeling_gemma_4_e2b_it_hybrid.py",
    "README.md",
    "custom_generate/generate.py",
    "custom_generate/requirements.txt",
)

# Tokenizer / chat-template / generation files copied verbatim from the base.
BASE_AUX_FILES = (
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
    "chat_template.json",
    "generation_config.json",
    "vocab.json",
    "merges.txt",
)

# --- MLX single-file model (mlx-lm `model_file` mechanism, >= 0.30.1) -------
# The built repo ships mlx/gemma_4_e2b_it_hybrid.py at its root, and
# config.json.template sets "model_file": "gemma_4_e2b_it_hybrid.py", so
# `mlx_lm.load` builds the hybrid Model (with the probe) from this repo or any
# conversion of it that preserves both. transformers ignores the extra key.
MLX_MODEL_FILE = "gemma_4_e2b_it_hybrid.py"
MLX_SOURCE = HERE / "mlx" / MLX_MODEL_FILE

# Keys of the base config that must not leak into the hybrid config.
STRIP_BASE_KEYS = (
    "architectures",
    "auto_map",
    "model_type",
    "transformers_version",
    "_name_or_path",
    "_commit_hash",
    "model_file",
)

SAFETENSORS_INDEX = "model.safetensors.index.json"
MAX_SHARD_BYTES_DEFAULT = 4 * 1024**3


def resolve_probe(explicit: str | None) -> Path:
    if explicit:
        path = Path(explicit)
        if not path.exists():
            sys.exit(f"probe checkpoint not found: {path}")
        return path
    for candidate in PROBE_CANDIDATES:
        if candidate.exists():
            return candidate
    sys.exit(
        "could not locate gemma_e2b_probe.npz; pass --probe explicitly "
        f"(searched: {', '.join(str(c) for c in PROBE_CANDIDATES)})"
    )


def resolve_base(base: str, revision: str | None) -> Path:
    path = Path(base)
    if path.exists():
        return path
    from huggingface_hub import snapshot_download

    print(f"downloading base checkpoint {base} ...")
    return Path(
        snapshot_download(
            repo_id=base,
            revision=revision,
            allow_patterns=[
                "*.safetensors",
                "*.json",
                "*.model",
                "*.jinja",
                "merges.txt",
            ],
        )
    )


def base_weight_files(base_dir: Path) -> list[Path]:
    index_path = base_dir / SAFETENSORS_INDEX
    if index_path.exists():
        index = json.loads(index_path.read_text())
        shards = sorted(set(index["weight_map"].values()))
        return [base_dir / shard for shard in shards]
    files = sorted(base_dir.glob("model*.safetensors"))
    if not files:
        sys.exit(f"no safetensors weights found in {base_dir}")
    return files


def make_key_remapper(base_config: dict):
    """Key remapper for the base checkpoint.

    Flat causal-LM checkpoints pass through unchanged. Multimodal checkpoints
    (config with ``text_config``) keep only the language tower and ``lm_head``,
    remapped onto the causal-LM layout (``model.*``).
    """
    if "text_config" not in base_config:
        return lambda key: key

    def remap(key: str) -> str | None:
        for prefix in ("model.language_model.", "language_model.model."):
            if key.startswith(prefix):
                return "model." + key[len(prefix) :]
        if key.startswith("language_model.lm_head."):
            return key[len("language_model.") :]
        if key.startswith("lm_head."):
            return key
        return None  # vision/audio towers, multimodal embedders, ...

    return remap


class ShardWriter:
    """Accumulates tensors and writes size-limited safetensors shards."""

    def __init__(self, out_dir: Path, max_shard_bytes: int) -> None:
        self.out_dir = out_dir
        self.max_shard_bytes = max_shard_bytes
        self._current: dict = {}
        self._current_bytes = 0
        self._temp_files: list[Path] = []
        self._weight_map: dict[str, int] = {}
        self._total_bytes = 0

    def add(self, name: str, tensor) -> None:
        size = tensor.numel() * tensor.element_size()
        if self._current and self._current_bytes + size > self.max_shard_bytes:
            self._flush()
        self._current[name] = tensor.contiguous()
        self._current_bytes += size
        self._weight_map[name] = len(self._temp_files)
        self._total_bytes += size

    def _flush(self) -> None:
        from safetensors.torch import save_file

        if not self._current:
            return
        temp = self.out_dir / f"model-shard-{len(self._temp_files):05d}.safetensors.tmp"
        save_file(self._current, str(temp), metadata={"format": "pt"})
        self._temp_files.append(temp)
        self._current = {}
        self._current_bytes = 0

    def finalize(self) -> None:
        self._flush()
        count = len(self._temp_files)
        if count == 1:
            self._temp_files[0].rename(self.out_dir / "model.safetensors")
            return
        names = [f"model-{i + 1:05d}-of-{count:05d}.safetensors" for i in range(count)]
        for temp, name in zip(self._temp_files, names):
            temp.rename(self.out_dir / name)
        index = {
            "metadata": {"total_size": self._total_bytes},
            "weight_map": {key: names[i] for key, i in self._weight_map.items()},
        }
        (self.out_dir / SAFETENSORS_INDEX).write_text(json.dumps(index, indent=2, sort_keys=True))


def build_config(base_config: dict, probe_layer: int | None, out_dir: Path) -> dict:
    template = json.loads((SOURCE_DIR / "config.json.template").read_text())
    template.pop("__doc__", None)
    overrides = {k: v for k, v in template.items() if v != "<from base config>"}

    text_config = dict(base_config.get("text_config") or base_config)
    for key in STRIP_BASE_KEYS:
        text_config.pop(key, None)

    merged = {**text_config, **overrides}
    if probe_layer is not None:
        merged["probe_layer"] = probe_layer

    num_layers = merged.get("num_hidden_layers", 30)
    if not 0 <= merged["probe_layer"] < num_layers:
        sys.exit(
            f"probe_layer={merged['probe_layer']} is out of range for a model with "
            f"{num_layers} layers; pass --probe-layer"
        )
    hidden_size = merged.get("hidden_size")
    if hidden_size is not None and hidden_size != merged["probe_feature_size"]:
        sys.exit(
            f"base hidden_size={hidden_size} does not match "
            f"probe_feature_size={merged['probe_feature_size']}; this probe was trained "
            "for google/gemma-4-E2B-it"
        )

    (out_dir / "config.json").write_text(json.dumps(merged, indent=2, sort_keys=True) + "\n")
    return merged


def merge_weights(base_dir: Path, base_config: dict, probe: Path, out_dir: Path, max_shard: int):
    import torch
    from safetensors import safe_open

    remap = make_key_remapper(base_config)
    writer = ShardWriter(out_dir, max_shard)

    copied = dropped = 0
    for shard in base_weight_files(base_dir):
        with safe_open(str(shard), framework="pt") as f:
            for key in f.keys():
                new_key = remap(key)
                if new_key is None:
                    dropped += 1
                    continue
                writer.add(new_key, f.get_tensor(key))
                copied += 1

    with np.load(probe) as state:
        for key in state.files:
            tensor = torch.from_numpy(np.ascontiguousarray(state[key].astype(np.float32)))
            writer.add(f"handoff_probe.{key}", tensor)

    writer.finalize()
    print(f"weights: {copied} base tensors copied, {dropped} dropped, "
          f"{len(np.load(probe).files)} probe tensors added")


def copy_code_and_aux(base_dir: Path, out_dir: Path) -> None:
    for rel in CODE_FILES:
        src = SOURCE_DIR / rel
        dst = out_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    # Ship the mlx-lm single-file model referenced by config.json's "model_file".
    shutil.copy2(MLX_SOURCE, out_dir / MLX_MODEL_FILE)
    for name in BASE_AUX_FILES:
        src = base_dir / name
        if src.exists():
            shutil.copy2(src, out_dir / name)


def push(out_dir: Path, repo_id: str) -> None:
    import os

    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("--push requires the HF_TOKEN environment variable")
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(folder_path=str(out_dir), repo_id=repo_id, repo_type="model")
    print(f"pushed to https://huggingface.co/{repo_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True,
                        help="path or HF id of the google/gemma-4-E2B-it checkpoint")
    parser.add_argument("--out", required=True, help="output repo directory")
    parser.add_argument("--probe", default=None,
                        help="path to gemma_e2b_probe.npz (default: auto-detect in this repo)")
    parser.add_argument("--probe-layer", type=int, default=None,
                        help="override probe_layer (default: value from config.json.template)")
    parser.add_argument("--revision", default=None, help="base checkpoint revision (HF id only)")
    parser.add_argument("--max-shard-size", type=int, default=MAX_SHARD_BYTES_DEFAULT,
                        help="maximum safetensors shard size in bytes")
    parser.add_argument("--push", default=None, metavar="REPO_ID",
                        help="upload the built repo to the Hub (requires HF_TOKEN)")
    args = parser.parse_args()

    probe = resolve_probe(args.probe)
    base_dir = resolve_base(args.base, args.revision)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_config = json.loads((base_dir / "config.json").read_text())
    build_config(base_config, args.probe_layer, out_dir)
    merge_weights(base_dir, base_config, probe, out_dir, args.max_shard_size)
    copy_code_and_aux(base_dir, out_dir)
    print(f"repo assembled in {out_dir}")

    if args.push:
        push(out_dir, args.push)


if __name__ == "__main__":
    main()
