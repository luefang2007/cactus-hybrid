"""Gemma4E2BItHybridForCausalLM: vLLM model wrapper for Cactus-Compute/gemma-4-e2b-it-hybrid.

Subclasses vLLM's in-tree ``Gemma4ForCausalLM`` and adds the handoff probe:

* loads the ``handoff_probe.*`` weights from the HF checkpoint (the module
  attribute is named ``handoff_probe`` so ``AutoWeightsLoader`` picks the
  checkpoint keys up automatically, no custom ``load_weights`` needed);
* captures the output of decoder layer ``probe_layer_index`` (default 28)
  for every token of every forward step via the Eagle3 aux-hidden-state
  mechanism (``set_aux_hidden_state_layers``), which is torch.compile- and
  piecewise-cudagraph-safe because the capture is traced into the compiled
  ``Gemma4Model`` graph;
* runs the per-token probe frontend (LayerNorm + proj + relu -> float32
  [T, 32]) on the captured rows and scatters them into a paged
  probe-feature cache indexed by the KV-cache ``slot_mapping`` of a
  non-KV-shared full-attention layer.

Keying the feature cache by KV slot (mirroring the extract_hidden_states
feature's CacheOnlyAttentionLayer) makes the row->request mapping
order-independent: the flattened batch can interleave prefill and decode
tokens of many requests in any order, and preempted/recomputed tokens
simply overwrite their slots. The scheduler-side connector reads the rows
back at request-finish time using the request's block ids for the same
KV-cache group (see ``connector.py``).
"""

from __future__ import annotations

import torch

from vllm.config import VllmConfig
from vllm.config.kv_transfer import KVTransferConfig
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.models.gemma4 import Gemma4ForCausalLM, _get_text_config

from . import _state
from .probe import HandoffProbe

logger = init_logger(__name__)

CONNECTOR_CLASS_NAME = "Gemma4E2BItHybridConnector"

# Initial probe-feature cache capacity (slots). 2**18 slots * 32 * fp32
# = 32 MiB; the cache doubles on demand up to the KV-cache slot count.
_INITIAL_CACHE_SLOTS = 1 << 18


def _uses_gemma_4_e2b_it_hybrid_connector(kv_transfer_config: KVTransferConfig | None) -> bool:
    """True iff the Gemma4E2BItHybrid KV connector is configured (directly)."""
    if kv_transfer_config is None:
        return False
    if kv_transfer_config.kv_connector == CONNECTOR_CLASS_NAME:
        return True
    # MultiConnector nesting is not supported (documented limitation), but
    # detect it so the probe at least activates.
    for sub in kv_transfer_config.kv_connector_extra_config.get("connectors", []):
        if isinstance(sub, dict) and sub.get("kv_connector") == CONNECTOR_CLASS_NAME:
            return True
    return False


class Gemma4E2BItHybridForCausalLM(Gemma4ForCausalLM):
    """Gemma-4-E2B-it + handoff-probe head.

    Without the Gemma4E2BItHybrid KV connector configured, this behaves exactly
    like ``Gemma4ForCausalLM`` (the probe weights are still loaded, but no
    aux hidden states are captured and no per-step work is added).
    """

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)

        text_config = _get_text_config(vllm_config.model_config.hf_config)

        # Probe module. Attribute name == checkpoint prefix ("handoff_probe")
        # so AutoWeightsLoader loads handoff_probe.* checkpoint keys into it.
        self.handoff_probe = HandoffProbe(hidden_size=text_config.hidden_size)

        # Decoder layer whose OUTPUT feeds the probe (HF layer indexing).
        self.probe_layer_index = int(
            getattr(text_config, "handoff_probe_layer_index", 28)
        )

        self._probe_enabled = _uses_gemma_4_e2b_it_hybrid_connector(
            vllm_config.kv_transfer_config
        )
        self._probe_cache: torch.Tensor | None = None
        self._probe_slot_layer_name: str | None = None

        if not self._probe_enabled:
            logger.info(
                "gemma-4-e2b-it-hybrid: Gemma4E2BItHybridConnector not configured; serving "
                "text-only (no confidence in responses)."
            )
            return

        # --- Configurations the probe capture cannot survive: fail fast. ---
        if vllm_config.cache_config.kv_sharing_fast_prefill:
            raise ValueError(
                "gemma-4-e2b-it-hybrid: --kv-sharing-fast-prefill bypasses aux hidden "
                "state capture (Gemma4Model.fast_prefill_forward); disable it "
                "or remove the Gemma4E2BItHybridConnector."
            )
        if vllm_config.speculative_config is not None:
            raise ValueError(
                "gemma-4-e2b-it-hybrid: speculative decoding is not supported with the "
                "handoff probe (both consume the aux-hidden-state channel); "
                "disable speculative decoding or remove the "
                "Gemma4E2BItHybridConnector."
            )
        if vllm_config.parallel_config.pipeline_parallel_size > 1:
            raise ValueError(
                "gemma-4-e2b-it-hybrid: pipeline parallelism is not supported with the "
                "handoff probe (aux-hidden-state indices are rank-relative)."
            )

        if self.probe_layer_index >= len(self.model.layers):
            raise ValueError(
                f"gemma-4-e2b-it-hybrid: probe layer index {self.probe_layer_index} out "
                f"of range for {len(self.model.layers)} decoder layers."
            )

        # Aux-hidden-state index semantics (EagleModelMixin): index 0 is the
        # embedding output; index k (k >= 1) is the output of decoder layer
        # k-1. So "output of decoder layer index L" is aux index L + 1.
        self.set_aux_hidden_state_layers((self.probe_layer_index + 1,))

        # Slot addressing: use the slot_mapping of the first non-KV-shared
        # full-attention layer. Full-attention blocks persist for a request's
        # whole lifetime (sliding-window groups recycle out-of-window blocks,
        # which would invalidate old probe rows).
        self._probe_slot_layer_name = self._pick_slot_layer(text_config)

        _state.publish_probe(self.handoff_probe, self._probe_slot_layer_name)
        logger.info(
            "gemma-4-e2b-it-hybrid: handoff probe enabled (layer %d output, slot "
            "layer %s).",
            self.probe_layer_index,
            self._probe_slot_layer_name,
        )

    def _pick_slot_layer(self, text_config) -> str:
        num_layers = len(self.model.layers)
        num_shared = int(getattr(text_config, "num_kv_shared_layers", 0) or 0)
        layer_types = getattr(text_config, "layer_types", None)
        for idx in range(num_layers - num_shared):
            if layer_types is not None and layer_types[idx] != "full_attention":
                continue
            return self.model.layers[idx].self_attn.attn.layer_name
        raise ValueError(
            "gemma-4-e2b-it-hybrid: no non-KV-shared full-attention layer found; "
            "cannot key the probe feature cache."
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors=None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ):
        output = super().forward(
            input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs
        )
        if self._probe_enabled and isinstance(output, tuple):
            # (hidden_states, aux_hidden_states) — we requested exactly one
            # aux layer, consume it and hand the runner a plain tensor.
            hidden_states, aux_hidden_states = output
            self._capture_probe_features(aux_hidden_states)
            return hidden_states
        return output

    @torch.no_grad()
    def _capture_probe_features(self, aux_hidden_states: list[torch.Tensor]) -> None:
        """Frontend + scatter for one forward step.

        Runs eagerly in the (uncompiled) subclass forward, outside the
        compiled Gemma4Model graph, so per-step Python here is safe with the
        default piecewise cudagraph mode.
        """
        if not aux_hidden_states:
            return
        if not is_forward_context_available():
            return
        attn_metadata = get_forward_context().attn_metadata
        # None during dummy/profile/capture runs; a list under dual-batch
        # overlap (unsupported, documented) — skip in both cases.
        if not isinstance(attn_metadata, dict):
            return
        metadata = attn_metadata.get(self._probe_slot_layer_name)
        if metadata is None:
            return
        num_tokens = int(getattr(metadata, "num_actual_tokens", 0))
        slot_mapping = getattr(metadata, "slot_mapping", None)
        if slot_mapping is None or num_tokens <= 0:
            return

        x = aux_hidden_states[0][:num_tokens]  # layer-`probe_layer_index` output
        slots = slot_mapping[:num_tokens].to(torch.long)
        feats = self.handoff_probe.features(x)  # float32 [n, 32]

        valid = slots >= 0
        if not bool(valid.all()):
            slots = slots[valid]
            feats = feats[valid]
            if slots.numel() == 0:
                return

        cache = self._ensure_probe_cache(int(slots.max()) + 1, feats)
        cache[slots] = feats

    def _ensure_probe_cache(
        self, min_slots: int, like: torch.Tensor
    ) -> torch.Tensor:
        cache = self._probe_cache
        if cache is not None and cache.shape[0] >= min_slots:
            return cache
        new_size = max(
            min_slots,
            _INITIAL_CACHE_SLOTS,
            0 if cache is None else 2 * cache.shape[0],
        )
        new_cache = torch.zeros(
            (new_size, self.handoff_probe.feature_size),
            dtype=torch.float32,
            device=like.device,
        )
        if cache is not None:
            new_cache[: cache.shape[0]] = cache
        self._probe_cache = new_cache
        _state.publish_cache(new_cache)
        logger.debug(
            "gemma-4-e2b-it-hybrid: probe feature cache resized to %d slots (%.1f MiB).",
            new_size,
            new_cache.numel() * 4 / (1 << 20),
        )
        return new_cache
