"""Validate layerwise KV and pair DSA index buffers once per PD session."""

from __future__ import annotations

from typing import TYPE_CHECKING

import msgspec

from sglang.srt.disaggregation.base.conn import KVArgs, StateType
from sglang.srt.disaggregation.mooncake.buffers import BufferKeys, MooncakeBufferKey
from sglang.srt.disaggregation.utils import build_transfer_entry_pairs

if TYPE_CHECKING:
    from sglang.srt.disaggregation.mooncake.peer_info import KVArgsRegisterInfo


class _DcpIndexK(msgspec.Struct, frozen=True):
    """DSA index-K buffers paired with the peer's, for DCP token relayout."""

    src_keys: tuple[MooncakeBufferKey, ...]
    dst_keys: tuple[MooncakeBufferKey, ...]
    # Local base addresses, for packing into the pack buffer.
    src_ptrs: tuple[int, ...]
    page_bytes: int
    # NPU target and draft may differ. Other pools use their shared format.
    token_bytes: tuple[int, int] | None = None


class DSATailPlan(msgspec.Struct, frozen=True):
    """Matched key/score entries for the existing request-slot sender."""

    src_keys: tuple[MooncakeBufferKey, ...]
    dst_keys: tuple[MooncakeBufferKey, ...]
    src_lens: list[int]
    dst_lens: list[int]


class DSAIndexPlan(msgspec.Struct, frozen=True):
    # A pair of effective page strides for the ordinary state sender. None
    # skips that sender, including when both token groups are empty.
    page_lens: tuple[list[int], list[int]] | None = None
    target: _DcpIndexK | None = None
    draft: _DcpIndexK | None = None
    tail: DSATailPlan | None = None


def validate_mla_kv_rows(args: KVArgs, peer: KVArgsRegisterInfo) -> list[int] | None:
    """Validate V2 MLA/DSA main KV, including layer shards and draft-only stages."""
    if not 0 <= peer.dst_dcp_rank < peer.dst_dcp_size:
        raise ValueError("Invalid Decode DCP rank")
    src, dst = args.kv_layer_ids, peer.dst_kv_layer_ids
    n_src, n_dst = len(args.kv_data_ptrs), len(peer.dst_kv_ptrs)
    draft_count = peer.num_draft_entries or 0
    if not (
        len(src) == len(args.kv_item_lens) == n_src
        and len(dst) == len(peer.dst_kv_item_lens) == n_dst
        and 0 <= args.num_draft_entries <= n_src
        and 0 <= draft_count <= n_dst
    ):
        raise ValueError(
            "Layerwise KV requires layer IDs and row lengths for every buffer"
        )

    # A non-MLA draft may export distinct K and V entries for the same layer.
    src_target = n_src - args.num_draft_entries
    dst_target = n_dst - draft_count
    if (
        len(set(src[:src_target])) != src_target
        or len(set(dst[:dst_target])) != dst_target
    ):
        raise ValueError("Layerwise KV requires one combined buffer per target layer")

    relayout = peer.requires_dcp_relayout
    widths = []
    for s, d in build_transfer_entry_pairs(src, dst, n_src, n_dst):
        draft = s >= src_target
        if draft != (d >= dst_target):
            raise ValueError(f"KV layer {src[s]} has conflicting target/draft roles")
        row, other = args.kv_item_lens[s], peer.dst_kv_item_lens[d]
        if not row or not other:
            widths.append(0)
            continue
        if not args.kv_data_ptrs[s] or not peer.dst_kv_ptrs[d]:
            raise ValueError(f"KV layer {src[s]} has a missing buffer")
        # P1 -> Dn widens only replicated draft allocations. Compare exact
        # byte lengths before dividing, so a partial token cannot be rounded off.
        expanded = relayout and draft and not peer.dst_draft_rows_dcp_collapsed
        expected = row * peer.dst_dcp_size if expanded else row
        if row % args.page_size or other != expected:
            raise ValueError(
                f"KV layer {src[s]} row bytes disagree: prefill={row}, decode={other}"
            )
        widths.append(row // args.page_size)
    return widths if relayout else None


def _decode_index_placement(
    peer: KVArgsRegisterInfo, i: int, page_size: int
) -> tuple[bool, set[int]]:
    """Recover placement from the existing per-tensor page spans and KV IDs."""
    if i >= min(
        len(peer.dst_state_layer_ids),
        len(peer.dst_state_item_lens),
        len(peer.dst_state_data_ptrs),
        len(peer.dst_state_dim_per_tensor),
    ):
        raise ValueError("Missing Decode DSA state registration")
    ids = peer.dst_state_layer_ids[i]
    spans = peer.dst_state_dim_per_tensor[i]
    if len(spans) != len(ids):
        raise ValueError("Missing Decode DSA index page spans")
    kv_ids = peer.dst_kv_layer_ids
    n = peer.num_draft_entries or 0
    draft_ids = set(kv_ids[-n:]) if n else set()
    # The target defines the shared state page IDs. Draft physical pages
    # always cover one KV page, including when their allocation row is wider.
    target_spans = set()
    for layer, span in zip(ids, spans, strict=True):
        if layer in draft_ids:
            if span != page_size:
                raise ValueError("Invalid Decode draft index page span")
        else:
            target_spans.add(span)
    if target_spans == {page_size} or (not target_spans and peer.dst_dcp_size == 1):
        return False, draft_ids
    if target_spans == {page_size * peer.dst_dcp_size}:
        return True, draft_ids
    raise ValueError("Inconsistent Decode target index page spans")


def _build_tail_plan(
    args: KVArgs,
    peer: KVArgsRegisterInfo,
    local: BufferKeys,
    remote: BufferKeys,
    index: int,
    draft_ids: set[int],
) -> DSATailPlan:
    """K and score must both exist. Ring lengths may differ between peers."""
    tail = args.state_types.index(StateType.DSA_TAIL)
    if tail >= min(
        len(peer.dst_state_layer_ids),
        len(peer.dst_state_item_lens),
        len(peer.dst_state_data_ptrs),
    ):
        raise ValueError("Missing Decode KPool tail registration")
    ids = peer.dst_state_layer_ids[index]
    target = [layer for layer in ids if layer not in draft_ids]
    draft = [layer for layer in ids if layer in draft_ids]
    expected = target * 2 + draft * 2
    rows = peer.dst_state_item_lens[tail]
    ptrs = peer.dst_state_data_ptrs[tail]
    if peer.dst_state_layer_ids[tail] != expected or not (
        len(rows) == len(ptrs) == len(expected)
    ):
        raise ValueError("Decode KPool tail must register key and score per layer")
    live = {
        layer
        for layer, size in zip(ids, peer.dst_state_item_lens[index], strict=True)
        if size
    }
    for layer, size, ptr in zip(expected, rows, ptrs, strict=True):
        if (size and not ptr) or (layer in live and not size):
            raise ValueError(f"Decode KPool tail layer {layer} has a missing buffer")

    # Each layer occurs twice. Match K and score in wire order before
    # discarding elided rows, so either side can skip a different layer.
    src_rows = args.state_item_lens[tail]
    if len(src_rows) != len(local.state[tail]):
        raise ValueError("Prefill KPool tail lengths must cover every buffer")
    pairs = [
        (s, d)
        for s, d in build_transfer_entry_pairs(
            args.state_layer_ids[tail], expected, len(src_rows), len(rows)
        )
        if src_rows[s] and rows[d]
    ]
    return DSATailPlan(
        src_keys=tuple(local.state[tail][s] for s, _ in pairs),
        dst_keys=tuple(remote.state[tail][d] for _, d in pairs),
        src_lens=[src_rows[s] for s, _ in pairs],
        dst_lens=[rows[d] for _, d in pairs],
    )


def build_index_plan(
    args: KVArgs, peer: KVArgsRegisterInfo, local: BufferKeys, remote: BufferKeys
) -> DSAIndexPlan:
    """Validate NPU allocation rows before translating request page IDs."""
    layout = args.dsa_index_layout
    if layout is None or layout.index_page_size * layout.index_kpool != args.page_size:
        raise ValueError("NPU DSA index pages must cover one physical KV page")
    i = layout.state_index
    sharded, draft_ids = _decode_index_placement(peer, i, args.page_size)
    if layout.index_kpool > 1 and peer.dst_dcp_size > 1:
        raise ValueError("DSA KPool does not support DCP")
    if not peer.requires_dcp_relayout and layout.sharded != sharded:
        raise ValueError("Equal-width DCP peers must use the same index placement")
    if layout.draft_token_bytes is not None:
        src_dcp = 1 if peer.requires_dcp_relayout else peer.dst_dcp_size
        if layout.draft_pages_per_row != src_dcp or peer.dst_draft_rows_dcp_collapsed:
            raise ValueError("DSA requires replicated draft index rows")

    src_ids, dst_ids = args.state_layer_ids[i], peer.dst_state_layer_ids[i]
    # Unlike KPool key/score pairs, each V2 index layer has exactly one
    # entry, including elided layers. Never match a duplicate by occurrence.
    for side, ids, kv_ids in (
        ("Prefill", src_ids, args.kv_layer_ids),
        ("Decode", dst_ids, peer.dst_kv_layer_ids),
    ):
        layers = set(ids)
        if len(layers) != len(ids):
            raise ValueError(f"{side} DSA index has duplicate layer IDs")
        if not layers.issubset(kv_ids):
            raise ValueError(f"{side} DSA index layers require matching KV layer IDs")
    src_lens = list(args.state_item_lens[i])
    dst_lens = list(peer.dst_state_item_lens[i])
    if not (
        len(src_ids) == len(src_lens) == len(args.state_data_ptrs[i])
        and len(dst_ids) == len(dst_lens) == len(peer.dst_state_data_ptrs[i])
    ):
        raise ValueError("DSA index layer IDs and row lengths must cover every buffer")
    relayout = peer.requires_dcp_relayout and sharded
    target, draft = [], []
    for s, d in build_transfer_entry_pairs(
        src_ids, dst_ids, len(src_lens), len(dst_lens)
    ):
        layer = src_ids[s]
        is_draft = layout.is_draft(layer)
        if is_draft != (layer in draft_ids):
            raise ValueError(f"DSA layer {layer} has conflicting target/draft roles")
        if not src_lens[s] or not dst_lens[d]:
            src_lens[s] = 0
            continue
        if not args.state_data_ptrs[i][s] or not peer.dst_state_data_ptrs[i][d]:
            raise ValueError(f"DSA index layer {layer} has a missing buffer")
        # For P1 -> Dn only the replicated draft allocation grows by n.
        # Its physical key/scale page format is unchanged.
        row = layout.row_bytes(layer)
        scale = peer.dst_dcp_size if is_draft and peer.requires_dcp_relayout else 1
        if src_lens[s] != row or dst_lens[d] != row * scale:
            raise ValueError(
                f"DSA index layer {layer} row bytes: expected {(row, row * scale)}, "
                f"registered {(src_lens[s], dst_lens[d])}"
            )
        if not relayout:
            src_lens[s] = dst_lens[d] = layout.page_lens[s]
        elif is_draft:
            draft.append((s, d))
        else:
            target.append((s, d))

    if not relayout:
        tail = None
        if layout.index_kpool > 1:
            tail = _build_tail_plan(args, peer, local, remote, i, draft_ids)
        return DSAIndexPlan(
            page_lens=(src_lens, dst_lens) if any(src_lens) else None,
            tail=tail,
        )

    def group(pairs, widths):
        if not pairs:
            return None
        return _DcpIndexK(
            src_keys=tuple(local.state[i][s] for s, _ in pairs),
            dst_keys=tuple(remote.state[i][d] for _, d in pairs),
            src_ptrs=(),  # Ascend's pack buffer is sized for main KV only.
            page_bytes=src_lens[pairs[0][0]],
            token_bytes=widths,
        )

    return DSAIndexPlan(
        target=group(target, layout.target_token_bytes),
        draft=group(draft, layout.draft_token_bytes),
    )
