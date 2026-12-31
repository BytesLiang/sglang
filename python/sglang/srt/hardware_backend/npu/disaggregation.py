"""PD registration of Ascend token KV, index pages and request tails."""

from __future__ import annotations

from dataclasses import dataclass

from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.utils import remap_draft_layer_ids
from sglang.srt.layers.dcp.layout import dsa_index_k_page_tokens


@dataclass(frozen=True)
class DSAIndexLayout:
    """Physical index pages, distinct from allocator rows and TP slices.

    A page holds index_page_size keys followed by their optional scales.
    The draft uses global slots even when the target is token-sharded.
    """

    state_index: int
    # Payload IDs address these strides, which may be shorter than a draft row.
    page_lens: list[int]
    page_tokens: int
    index_page_size: int
    index_kpool: int
    target_token_bytes: tuple[int, int]
    # Draft IDs are remapped above the target model's global layer IDs.
    first_draft_layer: int | None = None
    draft_token_bytes: tuple[int, int] | None = None
    draft_pages_per_row: int = 1

    @property
    def sharded(self) -> bool:
        return self.page_tokens > self.index_page_size * self.index_kpool

    def is_draft(self, layer_id: int) -> bool:
        return self.first_draft_layer is not None and layer_id >= self.first_draft_layer

    def row_bytes(self, layer_id: int) -> int:
        """Bytes of a full allocation row, independent of the transfer path."""
        if not self.is_draft(layer_id):
            return self.index_page_size * sum(self.target_token_bytes)
        if self.draft_token_bytes is None:
            raise ValueError(f"Missing draft index format for layer {layer_id}")
        draft_page = self.index_page_size * sum(self.draft_token_bytes)
        return draft_page * self.draft_pages_per_row


def _index_draft(pool):
    from sglang.srt.hardware_backend.npu.memory_pool_npu import (
        NPUDSATokenToKVPoolV2,
        NPUMLATokenToKVPool,
    )

    if pool is None:
        return None
    view = pool.layer_router.wrapped_view() or pool
    if (
        isinstance(view, (NPUMLATokenToKVPool, NPUDSATokenToKVPoolV2))
        and view.index_head_dim is not None
    ):
        return view
    return None


def _token_bytes(pool):
    key = pool.index_key_bytes_per_token
    scale = pool.index_bytes_per_token - key
    if key <= 0 or scale < 0:
        raise ValueError(f"Invalid NPU index field widths: key={key}, scale={scale}")
    return key, scale


def describe_index_layout(target, draft_pool, kv_args) -> DSAIndexLayout:
    """Describe kernel pages without changing the pool's allocation strides."""
    draft = _index_draft(draft_pool)
    page_size = target.index_page_size
    kpool = target.index_kpool
    draft_pages = 1
    if draft is not None:
        if draft.index_page_size != page_size or draft.index_kpool != kpool:
            raise ValueError("Target and draft must use the same physical index pages")
        draft_pages, remainder = divmod(draft.page_size, page_size * kpool)
        if remainder or draft_pages < 1:
            raise ValueError("A draft index row must contain whole physical pages")

    i = kv_args.state_types.index(StateType.DSA)
    page_tokens = dsa_index_k_page_tokens(target.page_size)
    page_lens = kv_args.state_item_lens[i]
    first_draft = kv_args.hidden_kv_layers if draft is not None else None
    if first_draft is not None and draft_pages > 1 and page_tokens == target.page_size:
        # A replicated target names physical pages. Its draft allocation
        # still registers one full row per global DCP page.
        page_lens = [
            size // draft_pages if layer >= first_draft else size
            for layer, size in zip(kv_args.state_layer_ids[i], page_lens, strict=True)
        ]
    return DSAIndexLayout(
        state_index=i,
        page_lens=page_lens,
        page_tokens=page_tokens,
        index_page_size=page_size,
        index_kpool=kpool,
        target_token_bytes=_token_bytes(target),
        first_draft_layer=first_draft,
        draft_token_bytes=_token_bytes(draft) if draft is not None else None,
        draft_pages_per_row=draft_pages,
    )


def _index_layer_ids(pool, view, layerwise):
    if layerwise and view is not pool:
        # V2 keeps one index entry per owned KV layer, including empty rows.
        # The hybrid wrapper maps the child's local shard to model layer IDs.
        return pool.get_kv_layer_ids()
    return view.get_state_layer_ids()


def register_npu_indexer_state(add, pool, draft_pool, total_kv_layers):
    """Append index allocations and request tails as independent states."""
    from sglang.srt.hardware_backend.npu.memory_pool_npu import NPUDSATokenToKVPoolV2

    target = pool.layer_router.wrapped_view() or pool
    if target.index_head_dim is None:
        return
    layerwise = isinstance(target, NPUDSATokenToKVPoolV2)
    draft = _index_draft(draft_pool)
    if draft is not None and layerwise != isinstance(draft, NPUDSATokenToKVPoolV2):
        raise ValueError("Target and draft require compatible NPU index layouts")

    # Some legacy hybrid pools already export target Index-K with main KV.
    # Draft indices and request tails still travel as separate states.
    index_with_kv = not layerwise and target.pd_index_k_with_kv
    if index_with_kv:
        ptrs, lens, items, layer_ids = [], [], [], []
    else:
        ptrs, lens, items = target.get_state_buf_infos()
        layer_ids = _index_layer_ids(pool, target, layerwise)

    # Only layerwise NPU DSA uses the existing per-tensor dimensions for
    # page spans. A sharded target page covers DCP times as many global slots.
    spans = (
        [dsa_index_k_page_tokens(target.page_size)] * len(layer_ids)
        if layerwise
        else []
    )
    tail_ptrs, tail_lens, tail_items = target.get_compress_tail_buf_infos()
    # Keys and scores each retain the per-layer placeholders.
    tail_ids = layer_ids * 2 if layerwise and tail_ptrs else []

    if draft is not None:
        draft_ids = remap_draft_layer_ids(
            _index_layer_ids(draft_pool, draft, layerwise), total_kv_layers
        )
        draft_ptrs, draft_lens, draft_items = draft.get_state_buf_infos()
        ptrs = ptrs + draft_ptrs
        lens = lens + draft_lens
        items = items + draft_items
        layer_ids += draft_ids
        if layerwise:
            # Replicated drafts retain the full row stride in items, even
            # when a row contains several independently addressed pages.
            spans.extend([draft.index_page_size * draft.index_kpool] * len(draft_ids))

        draft_ptrs, draft_lens, draft_items = draft.get_compress_tail_buf_infos()
        tail_ptrs = tail_ptrs + draft_ptrs
        tail_lens = tail_lens + draft_lens
        tail_items = tail_items + draft_items
        if layerwise and draft_ptrs:
            tail_ids.extend(draft_ids * 2)

    if ptrs or not index_with_kv:
        add(StateType.DSA, ptrs, lens, items, dim_per_tensor=spans, layer_ids=layer_ids)
    # A layer shard with no local rows still participates in the same state wire.
    if tail_ptrs or (layerwise and target.kpool_use_compress):
        add(StateType.DSA_TAIL, tail_ptrs, tail_lens, tail_items, layer_ids=tail_ids)
