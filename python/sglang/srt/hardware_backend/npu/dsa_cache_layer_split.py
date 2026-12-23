# SPDX-License-Identifier: Apache-2.0
"""Layer-sharded NPU MLA KV cache pool for context-parallel prefill.

NPU counterpart of ``sglang.srt.mem_cache.dsa_cache_layer_split.LayerSplitDSATokenToKVPool``:
splits the DSA MLA KV/indexer cache layers across context-parallel (CP) ranks so
each rank only materializes the layers it owns, reducing per-rank KV memory.
When a rank needs to read a layer it does not own, the owning rank broadcasts
that layer's buffer into a full-size per-rank remote scratch tensor.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, List, Optional, Tuple

import torch

from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.hardware_backend.npu.layer_split_mixin import (
    NPULayerSplitMixin,
    _SplitKindState,
)
from sglang.srt.hardware_backend.npu.memory_pool_npu import (
    NPUDSATokenToKVPool,
    NPUDSATokenToKVPoolV2,
    NPUIndexKeyCache,
    NPUMLATokenToKVPool,
)
from sglang.srt.mem_cache.memory_pool import unwrap_write_loc
from sglang.srt.utils.device import is_npu

if is_npu():
    from sgl_kernel_npu.operators.mem_cache import scatter_nd_update_

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention

logger = logging.getLogger(__name__)

KIND_KV = "kv"
KIND_INDEX = "index"


class LayerSplitNPUIndexKeyCache(NPUIndexKeyCache):
    """Broadcast whole byte pages so keys and scales have the same lifetime."""

    def __init__(self, pool: LayerSplitNPUDSATokenToKVPoolV2, index_buf_size: int):
        super().__init__(pool, index_buf_size)
        remote_index_buffer = pool._allocate_remote_buffer(
            pool.skip_topk_layers,
            self._buffer_shape(self._num_pages(index_buf_size)),
            pool.index_k_with_scale_buffer_dtype,
        )
        pool._register_split_kind(KIND_INDEX, remote_index_buffer)

    def get_buffer(self, layer_id: int) -> torch.Tensor:
        pages = self.pool._read_split_buffer(
            KIND_INDEX, layer_id, self.pool.layer_transfer_counter
        )
        return self._kernel_view(pages)

    def get_local_buffer(self, layer_id: int) -> torch.Tensor:
        # Both scatter and in-place kernel writes borrow through this door.
        # Even ranks without local pages must invalidate their old copy.
        self.pool.invalidate_index_layer(layer_id)
        return super().get_local_buffer(layer_id)


class LayerSplitNPUDSATokenToKVPoolV2(NPULayerSplitMixin, NPUDSATokenToKVPoolV2):
    """Owner-local writes and paired CP reads of combined rows and index pages."""

    def __init__(self, *args, layer_shard_rank: int, layer_shard_size: int, **kwargs):
        if not 0 <= layer_shard_rank < layer_shard_size:
            raise ValueError("Invalid NPU layer shard rank")
        if kwargs.get("enable_sparsity_driven_kv_offload"):
            raise ValueError("Layer sharding is incompatible with sparse KV offload")
        self._init_layer_split(layer_shard_rank, layer_shard_size)
        super().__init__(*args, **kwargs)
        self.layer_shard_start = self.start_layer + self._owned_local_layer_range()[0]

    def layer_buffer_rows(self, layer_index: int) -> int:
        if not self._is_local_layer_owned(layer_index):
            return 0
        return super().layer_buffer_rows(layer_index)

    def _create_buffers(self):
        # Resolve the NPU row layout before sizing the remote layer.
        super()._create_buffers()
        remote_kv_buffer = self._allocate_remote_buffer(
            self.skip_kv_layers,
            (self.size + self.page_size, 1, self.kv_cache_dim),
            self.store_dtype,
        )
        self._register_split_kind(KIND_KV, remote_kv_buffer)

    def _allocate_remote_buffer(
        self, skipped: List[bool], shape: Tuple[int, ...], dtype: torch.dtype
    ) -> Optional[torch.Tensor]:
        if all(
            skip or self._is_local_layer_owned(i)
            for i, skip in enumerate(skipped)
        ):
            return None
        with self.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
            return torch.empty(shape, dtype=dtype, device=self.device)

    @property
    def remote_kv_buffer(self) -> Optional[torch.Tensor]:
        """Combined KV rows shared by all remote layers."""
        return self._split_scratch(KIND_KV)

    @property
    def remote_index_buffer(self) -> Optional[torch.Tensor]:
        """Index pages containing keys and optional scales for one remote layer."""
        return self._split_scratch(KIND_INDEX)

    def _should_allocate_index_layer(self, local_layer_idx: int) -> bool:
        if not self._is_local_layer_owned(local_layer_idx):
            return False
        return super()._should_allocate_index_layer(local_layer_idx)

    def _create_index_key_cache(self) -> LayerSplitNPUIndexKeyCache:
        return LayerSplitNPUIndexKeyCache(self, self.index_buf_size)

    def get_kv_size_bytes(self):
        return super().get_kv_size_bytes() + sum(
            st.scratch.nbytes
            for st in self._ls_states.values()
            if st.scratch is not None
        )

    def _local_layer_idx(self, layer_id: int) -> int:
        i = layer_id - self.start_layer
        if not 0 <= i < self.layer_num:
            raise IndexError(f"Layer {layer_id} is outside this pool")
        return i

    def _local_buffer(self, kind: str, layer_id: int) -> torch.Tensor:
        i = self._local_layer_idx(layer_id)
        return self.kv_buffer[i] if kind == KIND_KV else self.index_key_cache.buffer[i]

    def _split_broadcast_units(self, kind, layer_id, index):
        # Transfer the encoded storage verbatim, including packed FP8 records.
        if self._is_layer_owned(layer_id):
            src = self._local_buffer(kind, layer_id)
            return [(src.view(torch.uint8), None)]
        return [(None, self._split_scratch(kind).view(torch.uint8))]

    def _skipped(self, kind: str, layer_id: int) -> bool:
        i = self._local_layer_idx(layer_id)
        return self.skip_kv_layers[i] if kind == KIND_KV else self.skip_topk_layers[i]

    def _read_split_buffer(self, kind, layer_id, counter=None):
        if self._skipped(kind, layer_id):
            return self._local_buffer(kind, layer_id)
        # All ranks enter the same collective, including the source.
        self._ensure_remote_kind(kind, layer_id, layer_transfer_counter=counter)
        if self._is_layer_owned(layer_id):
            return self._local_buffer(kind, layer_id)
        return self.remote_kv_buffer if kind == KIND_KV else self.remote_index_buffer

    def _read_buffer(self, layer_id: int) -> torch.Tensor:
        # The public MLA getters already wait for layer_transfer_counter.
        rows = self._read_split_buffer(KIND_KV, layer_id)
        if self._backed_view_rows is None:
            return rows
        return rows[: self._backed_view_rows]

    def get_kv_buffer_shape(self) -> Tuple[torch.Size, torch.Size]:
        # Shape probes can run on a single rank. Reading a layer here would
        # launch a collective and could evict an unrelated prefetch.
        rows = 0 if all(self.skip_kv_layers) else self.size + self.page_size
        if self._backed_view_rows is not None:
            rows = min(rows, self._backed_view_rows)

        def view_shape(width):
            # The MLA getters slice storage columns before viewing as self.dtype.
            columns = width * self.store_dtype.itemsize // self.dtype.itemsize
            return torch.Size((rows, 1, columns))

        return view_shape(self.kv_cache_dim), view_shape(self.kv_lora_rank)

    def _prefetch_layer(self, kind, layer_id, counter=None, transfer_idx=None):
        if self._skipped(kind, layer_id):
            return
        st = self._split_state(kind)
        if st.remote_layer_id == layer_id or st.pending_remote_layer_id == layer_id:
            return
        # One scratch per kind. A new kick immediately evicts the previous
        # layer, including when the subsequent read goes back to that layer.
        self._finalize_pending_kind(kind, set_remote_layer_id=False)
        st.remote_layer_id = None
        self._prefetch_kind(
            kind,
            layer_id,
            layer_transfer_counter=(
                self.layer_transfer_counter if counter is None else counter
            ),
            layer_transfer_idx=(
                layer_id - self.start_layer if transfer_idx is None else transfer_idx
            ),
        )

    def prefetch_kv_buffer(
        self,
        layer_id: int,
        layer_transfer_counter=None,
        layer_transfer_idx: Optional[int] = None,
        used_bound: Optional[int] = None,
    ) -> None:
        # A prefix alone cannot serve a full read without patching the new rows.
        self._prefetch_layer(
            KIND_KV, layer_id, layer_transfer_counter, layer_transfer_idx
        )

    def prefetch_index_k_buffer(
        self, layer_id: int, used_bound: Optional[int] = None
    ) -> None:
        self._prefetch_layer(KIND_INDEX, layer_id)

    def _invalidate_layer(self, kind, layer_id):
        if self._split_state(kind).pending_remote_layer_id == layer_id:
            self._finalize_pending_kind(kind, set_remote_layer_id=False)
        self._invalidate_kind_cache(kind, layer_id)

    def invalidate_index_layer(self, layer_id: int) -> None:
        self._invalidate_layer(KIND_INDEX, layer_id)

    def _can_write_kv(self, layer_id):
        self._invalidate_layer(KIND_KV, layer_id)
        return self._local_buffer(KIND_KV, layer_id).shape[0] != 0

    def set_kv_buffer(
        self,
        layer,
        loc_info,
        cache_k,
        cache_v,
        layer_id_override=None,
        *,
        cp_gathered_full=False,
        cp_gathered_chunk=False,
    ):
        # Gathered writes use the same owner-only path. The next read will
        # broadcast fresh data even if the prefix was prefetched before set.
        layer_id = layer.layer_id if layer_id_override is None else layer_id_override
        if self._can_write_kv(layer_id):
            super().set_kv_buffer(layer, loc_info, cache_k, cache_v, layer_id)

    def set_mla_kv_buffer(
        self, layer, loc_info, cache_k_nope, cache_k_rope, layer_id_override=None
    ):
        layer_id = layer.layer_id if layer_id_override is None else layer_id_override
        if self._can_write_kv(layer_id):
            super().set_mla_kv_buffer(
                layer, loc_info, cache_k_nope, cache_k_rope, layer_id
            )

    def _drain_broadcasts(self):
        for kind, st in self._ls_states.items():
            self._finalize_pending_kind(kind, set_remote_layer_id=False)
            st.remote_layer_id = None

    def move_kv_cache(self, tgt_loc, src_loc):
        if tgt_loc.numel():
            self._drain_broadcasts()
        super().move_kv_cache(tgt_loc, src_loc)

    def load_cpu_copy(
        self, kv_cache_cpu, indices, mamba_indices=None, req_pool_index=None
    ):
        self._drain_broadcasts()
        super().load_cpu_copy(kv_cache_cpu, indices, mamba_indices, req_pool_index)

    def _clear_buffers(self):
        self._drain_broadcasts()
        self._ls_states.clear()
        super()._clear_buffers()

    # PD offsets start at layer_shard_start. Preserve skipped entries within
    # the shard and slice the two tail halves independently.
    def get_contiguous_buf_infos(self):
        start, end = self._owned_local_layer_range()
        return tuple(items[start:end] for items in super().get_contiguous_buf_infos())

    def get_state_buf_infos(self):
        start, end = self._owned_local_layer_range()
        return tuple(items[start:end] for items in super().get_state_buf_infos())

    def get_compress_tail_buf_infos(self):
        start, end = self._owned_local_layer_range()
        return tuple(
            items[start:end] + items[self.layer_num + start : self.layer_num + end]
            for items in super().get_compress_tail_buf_infos()
        )

    def get_kv_layer_ids(self):
        start, end = self._owned_local_layer_range()
        return list(range(self.start_layer + start, self.start_layer + end))

    def get_state_layer_ids(self):
        start, end = self._owned_local_layer_range()
        return list(self.model_layer_ids[start:end])

    def get_kv_transfer_layer_span(self, num_entries: int) -> int:
        start, end = self._owned_local_layer_range()
        if num_entries != end - start:
            raise ValueError("Expected one KV transfer entry per owned layer")
        return num_entries


class LayerSplitNPUMLATokenToKVPool(NPULayerSplitMixin, NPUMLATokenToKVPool):
    """NPU MLA KV pool that shards layers across CP ranks with owner-broadcast reads.

    Layout: ``k_buffer``/``v_buffer`` (and the indexer buffers) keep their stacked
    layer-first shape, but dim 0 holds only the *owned* layers; ``_kv_local_offset``
    rebases a global layer id onto the owned rows. Reads of non-owned layers
    broadcast the owner's layer buffer into the dedicated ``remote_*`` scratch
    tensors.
    """

    def __init__(
        self,
        *args,
        layer_shard_rank: int,
        layer_shard_size: int,
        **kwargs,
    ):
        self._init_layer_split(layer_shard_rank, layer_shard_size)
        super().__init__(*args, **kwargs)
        # First global layer index owned by this rank (used by PD transfer to
        # label the contiguous owned-buffer range).
        self.layer_shard_start = self.start_layer + self._owned_local_layer_range()[0]

    def _create_buffers(self):
        self._log_layer_shard_plan("MLA")
        if self.enable_sparsity_driven_kv_offload:
            raise ValueError(
                "--enable-dsa-cache-layer-split is incompatible with "
                "sparsity-driven KV offload"
            )
        owned_start, owned_end = self._owned_local_layer_range()
        num_owned = owned_end - owned_start
        # Rebuild the indexer bookkeeping over owned layers only: the base
        # read/write paths resolve index buffers via _get_indexer_slot and
        # iterate self.indexer_layer_ids for transfer/state metadata.
        self.indexer_layer_ids = tuple(
            layer_id
            for layer_id in self.indexer_layer_ids
            if owned_start <= layer_id - self.start_layer < owned_end
        )
        self.num_indexer_layers = len(self.indexer_layer_ids)
        self.indexer_layer_id_to_slot = {
            layer_id: slot for slot, layer_id in enumerate(self.indexer_layer_ids)
        }
        kv_pages = self.size // self.page_size + self.kv_page_padding
        index_pages = self.index_size // self.index_page_size + self.index_page_padding

        with self.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
            self.k_buffer = torch.zeros(
                (
                    num_owned,
                    kv_pages,
                    self.page_size,
                    1,
                    self.kv_cache_dim,
                ),
                dtype=self.store_dtype,
                device=self.device,
            )
            self.v_buffer = torch.zeros(
                (
                    num_owned,
                    kv_pages,
                    self.page_size,
                    1,
                    self.kr_cache_dim,
                ),
                dtype=(
                    torch.bfloat16 if self.dsa_kv_cache_store_c8 else self.store_dtype
                ),
                device=self.device,
            )
            self.index_k_buffer = None
            if self.index_head_dim is not None:
                self.index_k_buffer = torch.zeros(
                    (
                        self.num_indexer_layers,
                        index_pages,
                        self.index_page_size,
                        1,
                        self.index_head_dim,
                    ),
                    dtype=self.store_dtype,
                    device=self.device,
                )
                if self.dsa_kv_cache_store_c8 and self.num_indexer_layers > 0:
                    from sglang.srt.layers.attention.dsa.dsa_npu_indexer import (
                        create_npu_hadamard_128,
                    )

                    self.index_k_scale_buffer = torch.zeros(
                        (*self.index_k_buffer.shape[:-2], 1),
                        dtype=torch.float32,
                        device=self.device,
                    )
                    self.indexer_hadamard_128 = create_npu_hadamard_128(
                        self.index_head_dim, self.device
                    )
            # Full-size remote scratch per buffer type, refreshed by the
            # owner-broadcast whenever a non-owned layer is read. K and V
            # live in ONE flat byte allocation (one allocation, two dtype
            # views).
            _v_dtype = (
                torch.bfloat16 if self.dsa_kv_cache_store_c8 else self.store_dtype
            )
            _k_bytes = (
                kv_pages
                * self.page_size
                * self.kv_cache_dim
                * torch.empty((), dtype=self.store_dtype).element_size()
            )
            _v_bytes = (
                kv_pages
                * self.page_size
                * self.kr_cache_dim
                * torch.empty((), dtype=_v_dtype).element_size()
            )
            remote_kv_all = torch.empty(
                _k_bytes + _v_bytes, dtype=torch.uint8, device=self.device
            )
            self.remote_k_buffer = (
                remote_kv_all[:_k_bytes]
                .view(self.store_dtype)
                .view(kv_pages, self.page_size, 1, self.kv_cache_dim)
            )
            # v_buffer is always materialized (bfloat16 in c8 mode), so the
            # remote v scratch mirrors that dtype instead of store_dtype.
            self.remote_v_buffer = (
                remote_kv_all[_k_bytes:]
                .view(_v_dtype)
                .view(kv_pages, self.page_size, 1, self.kr_cache_dim)
            )
            self._v_dtype = _v_dtype
            self._kv_capacity_tokens = kv_pages * self.page_size
            remote_index_k = None
            remote_index_scale = None
            if self.index_head_dim is not None:
                remote_index_k = torch.empty(
                    (index_pages, self.index_page_size, 1, self.index_head_dim),
                    dtype=self.store_dtype,
                    device=self.device,
                )
                if self.index_k_scale_buffer is not None:
                    remote_index_scale = torch.empty(
                        (index_pages, self.index_page_size, 1),
                        dtype=torch.float32,
                        device=self.device,
                    )
            self.remote_index_k_buffer = remote_index_k
            self.remote_index_k_scale_buffer = remote_index_scale

        # Row-space bound of the current kick's broadcast: rows [0, bound)
        # below the batch's patch-write region.
        self._kv_used_bound = 0
        self._idx_used_bound = 0
        self._register_split_kind(KIND_KV, remote_kv_all)
        self._register_split_kind(KIND_INDEX, remote_index_k)

    def get_kv_size_bytes(self):
        # Scratch storage is persistent and must be included in memory reports.
        size = super().get_kv_size_bytes()
        for st in self._ls_states.values():
            if st.scratch is not None:
                size += st.scratch.nbytes
        scale = getattr(self, "remote_index_k_scale_buffer", None)
        if scale is not None:
            size += scale.nbytes
        return size

    def _kv_local_offset(self, layer_id: int) -> int:
        owned_start, _ = self._owned_local_layer_range()
        return layer_id - self.start_layer - owned_start

    def _kv_buffer_layer_ids(self) -> range:
        owned_start, owned_end = self._owned_local_layer_range()
        return range(self.start_layer + owned_start, self.start_layer + owned_end)

    def _kv_slice_tokens(self, used_bound: Optional[int]) -> int:
        """Row-space slice of the remote scratches for a bound.
        The bound is POOL ROWS (token-major flat rows).
        """
        if not used_bound or used_bound <= 0:
            return self._kv_capacity_tokens
        return min(used_bound, self._kv_capacity_tokens)

    def _split_broadcast_units(
        self, kind: str, layer_id: int, index
    ) -> List[Tuple[Optional[torch.Tensor], torch.Tensor]]:
        is_owner = self._is_layer_owned(layer_id)
        if kind == KIND_KV:
            slice_tokens = self._kv_slice_tokens(index)
            if is_owner:
                offset = self._kv_local_offset(layer_id)
                return [
                    (
                        self.k_buffer[offset].view(-1, self.kv_cache_dim)[
                            :slice_tokens
                        ],
                        None,
                    ),
                    (
                        self.v_buffer[offset].view(-1, self.kr_cache_dim)[
                            :slice_tokens
                        ],
                        None,
                    ),
                ]
            return [
                (
                    None,
                    self.remote_k_buffer.view(-1, self.kv_cache_dim)[:slice_tokens],
                ),
                (
                    None,
                    self.remote_v_buffer.view(-1, self.kr_cache_dim)[:slice_tokens],
                ),
            ]
        assert kind == KIND_INDEX, kind
        cap_elems = self.remote_index_k_buffer.numel()
        cap_tokens = cap_elems // self.index_head_dim
        if index:
            n_tok = min(index, cap_tokens)
        else:
            n_tok = cap_tokens
        n_elems = n_tok * self.index_head_dim
        units = []
        if is_owner:
            slot = self.indexer_layer_id_to_slot.get(layer_id)
            units.append((self.index_k_buffer[slot].view(-1)[:n_elems], None))
            if self.index_k_scale_buffer is not None:
                units.append((self.index_k_scale_buffer[slot], None))
        else:
            units.append((None, self.remote_index_k_buffer.view(-1)[:n_elems]))
            if self.remote_index_k_scale_buffer is not None:
                units.append((None, self.remote_index_k_scale_buffer))
        return units

    def _maybe_view_dtype(self, buffer: torch.Tensor) -> torch.Tensor:
        if self.store_dtype != self.dtype:
            return buffer.view(self.dtype)
        return buffer

    def prefetch_index_k_buffer(
        self, layer_id: int, used_bound: Optional[int] = None
    ) -> None:
        """Kick off an owner-broadcast of ``layer_id``'s index-K scratch.

        Skipped for quant indexers: the fp32 scale rows are not covered
        by the patch-write path, so those configs keep the get-time broadcast.
        """
        if (
            self.remote_index_k_buffer is None
            or self.remote_index_k_scale_buffer is not None
        ):
            return
        self._idx_used_bound = used_bound or 0
        self._prefetch_kind(KIND_INDEX, layer_id, self._idx_used_bound)

    def prefetch_kv_buffer(
        self,
        layer_id: int,
        layer_transfer_counter=None,
        layer_transfer_idx: Optional[int] = None,
        used_bound: Optional[int] = None,
    ) -> None:
        """Kick off an owner-broadcast of ``layer_id``'s latent KV.

        One layer ahead of the read. This is the prefix-row delivery of the
        patch-write scheme: the broadcast carries the owner's pre-write bytes
        (prefix rows correct, this forward's new-token rows stale), and the
        layer's ``set_kv_buffer`` (``cp_gathered_chunk=True``) scatters the
        CP-gathered new rows on top and registers the layer so the get skips
        the broadcast entirely. Without the set-side patch-write the pending
        copy is discarded and the get falls back to the synchronous
        broadcast.
        """
        self._kv_used_bound = used_bound or 0
        self._prefetch_kind(
            KIND_KV,
            layer_id,
            self._kv_used_bound,
            layer_transfer_counter=layer_transfer_counter,
            layer_transfer_idx=layer_transfer_idx,
        )

    def get_kv_buffer(self, layer_id: int):
        self._ensure_remote_kind(
            KIND_KV, layer_id, layer_transfer_counter=self.layer_transfer_counter
        )
        if self._is_layer_owned(layer_id):
            return super().get_kv_buffer(layer_id)
        return (
            self._maybe_view_dtype(self.remote_k_buffer),
            self._maybe_view_dtype(self.remote_v_buffer),
        )

    def get_key_buffer(self, layer_id: int):
        self._ensure_remote_kind(
            KIND_KV, layer_id, layer_transfer_counter=self.layer_transfer_counter
        )
        if self._is_layer_owned(layer_id):
            return super().get_key_buffer(layer_id)
        return self._maybe_view_dtype(self.remote_k_buffer)

    def get_value_buffer(self, layer_id: int):
        self._ensure_remote_kind(
            KIND_KV, layer_id, layer_transfer_counter=self.layer_transfer_counter
        )
        if self._is_layer_owned(layer_id):
            return super().get_value_buffer(layer_id)
        return self._maybe_view_dtype(self.remote_v_buffer)

    def get_index_k_buffer(self, layer_id: int):
        if self.index_k_buffer is None:
            raise RuntimeError("NPU MLA index KV cache is not allocated.")
        # Every rank (owner included) goes through the broadcastable path so the
        # HCCL broadcast is paired across the CP group.
        self._ensure_remote_kind(
            KIND_INDEX, layer_id, layer_transfer_counter=self.layer_transfer_counter
        )
        if self._is_layer_owned(layer_id):
            return super().get_index_k_buffer(layer_id)
        return self._maybe_view_dtype(self.remote_index_k_buffer)

    def get_index_k_scale_buffer(self, layer_id: int):
        self._ensure_remote_kind(
            KIND_INDEX, layer_id, layer_transfer_counter=self.layer_transfer_counter
        )
        if self._is_layer_owned(layer_id):
            return super().get_index_k_scale_buffer(layer_id)
        return self.remote_index_k_scale_buffer

    def set_kv_buffer(
        self,
        layer: RadixAttention,
        loc_info: torch.Tensor,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
        cp_gathered_full: bool = False,
        cp_gathered_chunk: bool = False,
    ):
        layer_id = layer.layer_id
        st: _SplitKindState = self._split_state(KIND_KV)
        prefix_broadcast_pending = (
            st.pending_remote_broadcast and st.pending_remote_layer_id == layer_id
        )
        had_remote_copy = st.remote_layer_id == layer_id
        # Consume/invalidate the pending remote copy on EVERY rank
        # (before the owned-only early return), so the follow-up get-time
        # broadcast decision stays paired across the CP group. A write
        # this layer must re-broadcast on both ranks.
        if st.pending_remote_layer_id == layer_id:
            self._finalize_pending_kind(KIND_KV, set_remote_layer_id=False)
        self._invalidate_kind_cache(KIND_KV, layer_id)
        if (
            cp_gathered_full
            or (cp_gathered_chunk and (prefix_broadcast_pending or had_remote_copy))
        ) and self._remote_store_supported():
            if self._is_layer_owned(layer_id):
                super().set_kv_buffer(layer, loc_info, cache_k, cache_v)
                st.remote_layer_id = layer_id
            else:
                self._store_remote_copy(layer, loc_info, cache_k, cache_v)
            return
        if not self._is_layer_owned(layer_id):
            return
        super().set_kv_buffer(layer, loc_info, cache_k, cache_v)

    def _remote_store_supported(self) -> bool:
        """Whether the remote scratch can be seeded by the CP gather path.

        Must be config-only (identical on every rank) so the get-time
        broadcast decision stays paired across the CP group.
        """
        return not (self.use_combined_kv_buffer or self.use_fia_nz)

    def _store_remote_copy(
        self,
        layer: RadixAttention,
        loc_info: torch.Tensor,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
    ) -> None:
        """Cache a CP-gathered full-sequence copy into the remote scratch."""
        if self.use_combined_kv_buffer or self.use_fia_nz:
            return
        loc, _, _ = unwrap_write_loc(loc_info)
        if self.dsa_kv_cache_store_c8:
            if cache_v is None:
                cache_k, cache_v = cache_k.split(
                    [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
                )
            packed = self._pack_dsa_quant_kv_cache(cache_k, cache_v)
            scatter_nd_update_(
                self.remote_k_buffer.view(-1, 1, self.kv_cache_dim),
                loc.view(-1, 1),
                packed.view(-1, 1, self.kv_cache_dim),
            )
        else:
            if cache_v is None:
                cache_k, cache_v = cache_k.split(
                    [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
                )
            modelslim_kv_scheme = getattr(layer, "scheme", None)
            if modelslim_kv_scheme is not None:
                cache_k, cache_v, _ = modelslim_kv_scheme.quantize_cache(
                    cache_k, cache_v
                )
            elif cache_k.dtype != self.dtype:
                cache_k = cache_k.to(self.dtype)
                cache_v = cache_v.to(self.dtype)
            if self.store_dtype != self.dtype:
                cache_k = cache_k.view(self.store_dtype)
                cache_v = cache_v.view(self.store_dtype)
            scatter_nd_update_(
                self.remote_k_buffer.view(-1, 1, self.kv_lora_rank),
                loc.view(-1, 1),
                cache_k.view(-1, 1, self.kv_lora_rank),
            )
            scatter_nd_update_(
                self.remote_v_buffer.view(-1, 1, self.qk_rope_head_dim),
                loc.view(-1, 1),
                cache_v.view(-1, 1, self.qk_rope_head_dim),
            )
        self._split_state(KIND_KV).remote_layer_id = layer.layer_id

    def set_index_k_buffer(
        self,
        layer_id: int,
        loc: torch.Tensor,
        index_k: torch.Tensor,
        cp_gathered_full: bool = False,
        cp_gathered_chunk: bool = False,
    ):
        st: _SplitKindState = self._split_state(KIND_INDEX)
        prefix_broadcast_pending = (
            st.pending_remote_broadcast and st.pending_remote_layer_id == layer_id
        )
        had_remote_copy = st.remote_layer_id == layer_id
        if st.pending_remote_layer_id == layer_id:
            self._finalize_pending_kind(KIND_INDEX, set_remote_layer_id=False)
        # A write invalidates any cached remote copy before the owned-only
        # early return, so the next read re-broadcasts on every rank.
        self._invalidate_kind_cache(KIND_INDEX, layer_id)
        if (
            cp_gathered_full
            or (cp_gathered_chunk and (prefix_broadcast_pending or had_remote_copy))
        ) and self._remote_index_store_supported():
            if self._is_layer_owned(layer_id):
                super().set_index_k_buffer(layer_id, loc, index_k)
                st.remote_layer_id = layer_id
            else:
                self._store_remote_index_copy(layer_id, loc, index_k)
            return
        if not self._is_layer_owned(layer_id):
            return
        super().set_index_k_buffer(layer_id, loc, index_k)

    def _remote_index_store_supported(self) -> bool:
        # The quant indexer keeps a separate fp32 scale row per token that
        # the scratch store below does not handle; quant configs keep the
        # broadcast path. Config-only so the get-time broadcast decision
        # stays paired across the CP group.
        return self.remote_index_k_scale_buffer is None

    def _store_remote_index_copy(
        self,
        layer_id: int,
        loc: torch.Tensor,
        index_k: torch.Tensor,
    ) -> None:
        """Cache a CP-gathered full-sequence index row copy into the remote
        scratch, so the follow-up get_index_k_buffer read hits the cached
        layer instead of issuing a synchronous owner broadcast."""
        if index_k.dtype != self.dtype:
            index_k = index_k.to(self.dtype)
        if self.store_dtype != self.dtype:
            index_k = index_k.view(self.store_dtype)
        scatter_nd_update_(
            self.remote_index_k_buffer.view(-1, 1, self.index_head_dim),
            loc.view(-1, 1),
            index_k.view(-1, 1, self.index_head_dim),
        )
        self._split_state(KIND_INDEX).remote_layer_id = layer_id

    def set_index_k_scale_buffer(self, layer_id: int, loc, scale):
        self._invalidate_kind_cache(KIND_INDEX, layer_id)
        if not self._is_layer_owned(layer_id):
            return
        super().set_index_k_scale_buffer(layer_id, loc, scale)

    def invalidate_index_layer(self, layer_id: int) -> None:
        self._invalidate_kind_cache(KIND_INDEX, layer_id)

    def move_kv_cache(self, tgt_loc: torch.Tensor, src_loc: torch.Tensor):
        if tgt_loc.numel() == 0:
            return
        tgt_flat = tgt_loc.view(-1).long()
        src_flat = src_loc.view(-1).long()
        for offset in range(self.k_buffer.shape[0]):
            self.k_buffer[offset][tgt_flat] = self.k_buffer[offset][src_flat]
            self.v_buffer[offset][tgt_flat] = self.v_buffer[offset][src_flat]
        if self.index_k_buffer is not None:
            for slot in range(self.index_k_buffer.shape[0]):
                self.index_k_buffer[slot][tgt_flat] = self.index_k_buffer[slot][
                    src_flat
                ]
                if self.index_k_scale_buffer is not None:
                    self.index_k_scale_buffer[slot][tgt_flat] = (
                        self.index_k_scale_buffer[slot][src_flat]
                    )

    def get_kv_transfer_layer_span(self, num_entries: int) -> int:
        """Layer count covered by ``num_entries`` contiguous buf entries.

        ``get_contiguous_buf_infos`` reports attention KV groups only;
        indexer K and scales are registered separately as state.
        """
        groups = self._pd_kv_buffer_groups
        assert groups > 0 and num_entries % groups == 0, (
            f"layer-split transfer reported {num_entries} entries, "
            f"not a multiple of {groups} buffer groups"
        )
        return num_entries // groups

    def _mla_native_buffers(self):
        from sglang.srt.mem_cache.device_pool_info import MLASplitBuffers

        # The buffers hold only owned layers (dim 0 == owned layers), so the
        # host pool consumes them positionally without slicing: row i holds
        # owned layer i, addressed in the owned-row space.
        return MLASplitBuffers(
            k=self.k_buffer,
            v=self.v_buffer,
            index_k=self.index_k_buffer,
            index_scales=self.index_k_scale_buffer,
            index_layer_indices=(
                tuple(range(self.index_k_buffer.shape[0]))
                if self.index_k_buffer is not None
                else ()
            ),
            k_width=self.kv_cache_dim,
            v_width=self.kr_cache_dim,
            index_width=self.index_head_dim or 0,
        )

    def _mla_buffer_info(self):
        from sglang.srt.mem_cache.device_pool_info import MLABufferInfo

        info = super()._mla_buffer_info()
        owned = self.k_buffer.shape[0]
        return MLABufferInfo(
            buffers=self._mla_native_buffers(),
            native_buffers=self._mla_native_buffers,
            data_ptrs=None,
            layer_indices=tuple(range(owned)),
            device_layer_num=owned,
            page_size=info.page_size,
            kv_lora_rank=info.kv_lora_rank,
            qk_rope_head_dim=info.qk_rope_head_dim,
            kv_cache_dim=info.kv_cache_dim,
            dtype=info.dtype,
            device=info.device,
            packed_fp8=info.packed_fp8,
        )

    def get_cpu_copy(self, indices, mamba_indices=None, req_pool_index=None):
        torch.npu.synchronize()
        buf_of_layers = [
            self._get_cpu_offload_layer_buffers(i)
            if self._is_local_layer_owned(i)
            else []
            for i in range(self.layer_num)
        ]
        uses_global_slots_per_layer = []
        for buffers in buf_of_layers:
            # MLA K/V is rank-local under DCP; replicated indexer buffers keep
            # allocator-global slot identities (same convention as the base pool).
            uses_global_slots_per_layer.append(
                [self.is_draft_worker, self.is_draft_worker]
                + [True] * (len(buffers) - 2)
                if buffers
                else []
            )

        kv_cache_cpu = self._chunk_copy_npu_to_cpu(
            buf_of_layers, indices, uses_global_slots_per_layer
        )
        torch.npu.synchronize()
        return kv_cache_cpu

    def load_cpu_copy(
        self, kv_cache_cpu, indices, mamba_indices=None, req_pool_index=None
    ):
        torch.npu.synchronize()
        chunk_size = self.cpu_offloading_chunk_size
        for local_layer_id in range(self.layer_num):
            if not self._is_local_layer_owned(local_layer_id):
                continue
            buffers = self._get_cpu_offload_layer_buffers(local_layer_id)
            for i in range(0, len(indices), chunk_size):
                chunk_indices = indices[i : i + chunk_size]
                chunk = kv_cache_cpu[local_layer_id][i // chunk_size]
                cpu_index = 0
                for buffer, uses_global_slots in zip(
                    buffers,
                    [self.is_draft_worker, self.is_draft_worker]
                    + [True] * (len(buffers) - 2),
                    strict=True,
                ):
                    cpu = chunk[cpu_index]
                    cpu_index += 1
                    target_indices = self._copy_indices_for_buffer(
                        chunk_indices, uses_global_slots
                    )
                    assert cpu.shape[0] == len(target_indices)
                    buffer[target_indices] = cpu.to(buffer.device, non_blocking=True)
        torch.npu.synchronize()


class LayerSplitNPUDSATokenToKVPool(LayerSplitNPUMLATokenToKVPool, NPUDSATokenToKVPool):
    """Hybrid DSA constructor/layout with the NPU layer-split storage contract.

    The DSA constructor translates skipped indexer layers before the common
    NPU MLA constructor calls the split buffer allocator.
    """
