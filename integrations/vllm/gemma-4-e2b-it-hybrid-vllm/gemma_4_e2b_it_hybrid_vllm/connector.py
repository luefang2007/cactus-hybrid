"""Gemma4E2BItHybridConnector: KV connector that returns per-request confidence.

Modeled on vLLM's ``ExampleHiddenStatesConnector`` (extract_hidden_states
feature): per-request data is addressed by KV-cache block ids, and the
result is returned from the scheduler-side ``request_finished`` hook, which
is the sanctioned way to attach a per-request dict to the response — it
lands verbatim in ``kv_transfer_params`` of the chat-completions JSON.

Unlike the example connector, no data leaves the process: the model
(``model.py``) maintains a paged probe-feature cache keyed by KV slot, and
this connector finalizes it at request finish:

    rows  = feature-cache[slots of positions num_prompt-1 .. num_tokens-2]
    p_wrong = probe.attention_pool + MLP head over the first 1024 rows
    kv_transfer_params = {"confidence": 1 - p_wrong}

Serve flag (the connector is OPTIONAL — without it the model serves plain
text with no confidence):

    vllm serve Cactus-Compute/gemma-4-e2b-it-hybrid \
      --kv-transfer-config '{"kv_connector": "Gemma4E2BItHybridConnector", "kv_role": "kv_both", "kv_connector_module_path": "gemma_4_e2b_it_hybrid_vllm.connector"}'

Requires the scheduler and GPU worker in one process (default single-GPU
``UniProcExecutor``). With multi-process executors the connector degrades
to ``{"confidence": null}`` (see ``_state.py``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    SupportsHMA,
)
from vllm.logger import init_logger
from vllm.v1.core.sched.output import SchedulerOutput

from . import _state
from .probe import MAX_PROBE_ROWS

if TYPE_CHECKING:
    from vllm.forward_context import ForwardContext
    from vllm.v1.attention.backend import AttentionMetadata
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

logger = init_logger(__name__)


class Gemma4E2BItHybridConnectorMetadata(KVConnectorMetadata):
    """No per-step scheduler->worker metadata is needed."""


class Gemma4E2BItHybridConnector(KVConnectorBase_V1, SupportsHMA):
    """Store-nothing connector: reads the in-process probe-feature cache at
    request finish and emits ``{"confidence": <float>}``."""

    def __init__(
        self,
        vllm_config: "VllmConfig",
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ):
        super().__init__(
            vllm_config=vllm_config,
            role=role,
            kv_cache_config=kv_cache_config,
        )
        # Resolved lazily on first finished request (needs the worker-side
        # model to have published its slot layer name).
        self._group_id: int | None = None
        self._block_size: int | None = None
        self._warned_no_state = False

    # ==============================
    # Worker-side methods (no-ops: the model does all per-step work)
    # ==============================

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs: Any) -> None:
        pass

    def wait_for_layer_load(self, layer_name: str) -> None:
        pass

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: "AttentionMetadata",
        **kwargs: Any,
    ) -> None:
        pass

    def wait_for_save(self) -> None:
        pass

    # ==============================
    # Scheduler-side methods
    # ==============================

    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        # Nothing is ever loaded from an external KV cache.
        return 0, False

    def update_state_after_alloc(
        self,
        request: "Request",
        blocks: "KVCacheBlocks",
        num_external_tokens: int,
    ) -> None:
        pass

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        return Gemma4E2BItHybridConnectorMetadata()

    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        # Non-HMA path: the scheduler guarantees a single KV-cache group.
        return False, {"confidence": self._compute_confidence(request, block_ids, 0)}

    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        resolved = self._resolve_group()
        if resolved is None:
            return False, {"confidence": None}
        group_id, _ = resolved
        return False, {
            "confidence": self._compute_confidence(request, block_ids[group_id], group_id)
        }

    # ==============================
    # Internals
    # ==============================

    def _resolve_group(self) -> tuple[int, int] | None:
        """Find (kv_cache_group_id, block_size) of the probe's slot layer."""
        if self._group_id is not None and self._block_size is not None:
            return self._group_id, self._block_size
        state = _state.get()
        if state is None:
            self._warn_no_state()
            return None
        for group_id, group in enumerate(self._kv_cache_config.kv_cache_groups):
            if state.slot_layer_name in group.layer_names:
                self._group_id = group_id
                self._block_size = int(group.kv_cache_spec.block_size)
                return self._group_id, self._block_size
        logger.warning_once(
            "gemma-4-e2b-it-hybrid: probe slot layer %s not found in any KV cache "
            "group; confidence disabled.",
            state.slot_layer_name,
        )
        return None

    def _warn_no_state(self) -> None:
        if not self._warned_no_state:
            self._warned_no_state = True
            logger.warning(
                "gemma-4-e2b-it-hybrid: no in-process probe state found. The "
                "Gemma4E2BItHybridConnector needs the scheduler and GPU worker in "
                "the same process (single-GPU UniProcExecutor; TP/PP = 1). "
                "Responses will carry confidence: null."
            )

    def _compute_confidence(
        self,
        request: "Request",
        block_ids: list[int],
        group_id: int,
    ) -> float | None:
        """Pool the request's cached probe features into 1 - p_wrong.

        Runs synchronously inside request_finished, BEFORE the request's
        blocks are freed, so the slot->request mapping is still valid.
        """
        state = _state.get()
        if state is None or state.cache is None:
            self._warn_no_state()
            return None
        block_size = self._block_size
        if block_size is None:
            resolved = self._resolve_group()
            if resolved is None:
                return None
            _, block_size = resolved

        # Row t of the probe input is the position that predicted generated
        # token t: positions num_prompt-1 (row 0, the last prompt position)
        # through num_tokens-2 (the position that predicted the final
        # token). The final sampled token itself never went through a
        # forward pass, so num_tokens-1 has no row. Cap at 1024 rows.
        first = request.num_prompt_tokens - 1
        last = min(
            request.num_tokens - 2,
            request.num_computed_tokens - 1,
            first + MAX_PROBE_ROWS - 1,
            len(block_ids) * block_size - 1,
        )
        if first < 0 or last < first or not block_ids:
            return None

        try:
            positions = torch.arange(first, last + 1, dtype=torch.long)
            blocks = torch.tensor(block_ids, dtype=torch.long)
            slots = (
                blocks[positions // block_size] * block_size
                + positions % block_size
            ).to(state.cache.device)
            features = state.cache[slots]
            with torch.no_grad():
                p_wrong = state.probe.p_wrong_from_features(features)
            return 1.0 - float(p_wrong)
        except Exception:
            logger.exception(
                "gemma-4-e2b-it-hybrid: probe finalization failed for request %s "
                "(group %d); returning confidence: null.",
                request.request_id,
                group_id,
            )
            return None
