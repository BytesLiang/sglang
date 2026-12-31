"""PD registration and transfer of NPU MLA, index pages and request tails."""

import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from sglang.srt.disaggregation.ascend.conn import AscendKVManager
from sglang.srt.disaggregation.base.conn import KVArgs, KVPoll, StateType
from sglang.srt.disaggregation.checksum import KvChecksumComputer
from sglang.srt.disaggregation.common.header import TransportId, WireCodec
from sglang.srt.disaggregation.common.negotiation import LEGACY_WIRE, WireVersion
from sglang.srt.disaggregation.decode import DecodePreallocQueue
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager
from sglang.srt.disaggregation.mooncake.peer_info import KVArgsRegisterInfo
from sglang.srt.disaggregation.prefill import PrefillBootstrapQueue, _send_state_indices
from sglang.srt.disaggregation.utils import (
    build_kv_layer_ids,
    get_dsa_tail_state_indices,
    get_kv_transfer_buf_infos,
    kv_layout_signature,
    setup_state_kv_args,
)
from sglang.srt.hardware_backend.npu.dsa_cache_layer_split import (
    LayerSplitNPUDSATokenToKVPoolV2,
)
from sglang.srt.hardware_backend.npu.kv_capability import resolve_kv_capability
from sglang.srt.hardware_backend.npu.memory_pool_npu import (
    NPUDSATokenToKVPoolV2,
    NPUMLATokenToKVPoolV2,
)
from sglang.srt.mem_cache.kv_cache_dtype import QUANT_MODE_TOKEN_INT8
from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool
from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.mooncake_utils import attach_mooncake_transport, engine_writes
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _TransferCase(CustomTestCase):
    def setUp(self):
        super().setUp()
        for name, flags in (
            (
                "get_parallel",
                dict(
                    enable_kv_cache_sharding=False,
                    enable_dsa_cache_layer_split=False,
                ),
            ),
            ("get_memory", dict(enable_unified_memory=False)),
            ("get_spec", dict(speculative_algorithm=None)),
        ):
            self.enterContext(
                patch(
                    f"sglang.srt.disaggregation.mooncake.conn.{name}",
                    return_value=SimpleNamespace(**flags),
                )
            )


class TestLayerwiseNpuRegistration(_TransferCase):
    KPOOL = dict(
        page_size=512,
        index_kpool=4,
        index_kpool_compress=True,
        max_running_requests=2,
    )

    def setUp(self):
        super().setUp()
        self.enterContext(patch("sglang.srt.mem_cache.memory_pool._is_npu", True))
        self.enterContext(get_parallel().override(attn_dcp_size=1))

    @staticmethod
    def _pool(
        start, layers, *, page_size=128, dense=False, dtype=torch.bfloat16, **kwargs
    ):
        cls = NPUMLATokenToKVPoolV2 if dense else NPUDSATokenToKVPoolV2
        if "layer_shard_rank" in kwargs:
            cls = LayerSplitNPUDSATokenToKVPoolV2
        if not dense:
            kwargs.update(
                index_head_dim=128,
                kv_capability=resolve_kv_capability(
                    kv_cache_dtype=dtype, is_arch35=True, soc_name="test"
                ),
            )
        return cls(
            size=page_size * 10,
            page_size=page_size,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            layer_num=layers,
            start_layer=start,
            end_layer=start + layers,
            dtype=dtype,
            device="cpu",
            enable_memory_saver=False,
            **kwargs,
        )

    @staticmethod
    def _register(pool, draft=None):
        storage = StaticKVStorage(
            None,
            SimpleNamespace(storage=None, state=None, get_kvcache=lambda: pool),
            draft_token_to_kv_pool=draft,
            num_hidden_layers=12,
        )
        args = KVArgs()
        args.page_size = pool.page_size
        args.engine_rank = 0
        args.kv_data_ptrs, args.kv_data_lens, args.kv_item_lens = (
            get_kv_transfer_buf_infos(storage)
        )
        if draft is not None:
            ptrs, lens, items = draft.get_contiguous_buf_infos()
            args.kv_data_ptrs += ptrs
            args.kv_data_lens += lens
            args.kv_item_lens += items
            args.num_draft_entries = len(ptrs)
        args.kv_layer_ids = build_kv_layer_ids(
            token_to_kv_pool=pool,
            draft_token_to_kv_pool=draft,
            num_draft_entries=args.num_draft_entries,
            num_hidden_layers=12,
            storage=storage,
        )
        setup_state_kv_args(args, storage, draft, total_kv_layers=12)
        return args

    def test_dense_has_one_combined_entry_per_layer_and_no_state(self):
        pool = self._pool(8, 2, dense=True)
        args = self._register(pool)
        self.assertEqual(args.kv_layer_ids, [8, 9])
        self.assertEqual(
            args.kv_data_ptrs, [buf.data_ptr() for buf in pool.kv_buffer]
        )
        self.assertEqual(args.kv_item_lens, [128 * 576 * 2] * 2)
        self.assertEqual(args.state_types, [])

    def test_dense_pp_registration_checks_dcp_rows_without_an_indexer(self):
        source = self._side(1, False, start=1, dense=True, with_draft=False)
        destination = self._side(2, False, layers=2, dense=True, with_draft=False)
        for manager in (MooncakeKVManager, AscendKVManager):
            with self.subTest(manager=manager):
                mgr, info, writes = self._connect(manager, source, destination)
                self.assertFalse(mgr.state_layout_rejections)
                self.assertEqual(info.dcp_token_item_lens, [576 * 2])
                self.assertIsNone(mgr._peers["decode"].dsa_index_plan)
                info.dst_kv_item_lens[1] += 1
                mgr._on_register(info)
                self.assertIn("row bytes", mgr.state_layout_rejections["decode"])
                writes.assert_not_called()

    def test_kpool_keeps_independent_masks_and_draft_ids(self):
        target = self._pool(
            9,
            3,
            skip_kv_layers=[True, False, False],
            skip_topk_layers=[False, True, False],
            **self.KPOOL,
        )
        draft = self._pool(0, 1, **self.KPOOL)
        args = self._register(target, draft)
        self.assertEqual(args.kv_layer_ids, [9, 10, 11, 12])
        self.assertEqual(args.kv_item_lens, [0] + [512 * 1152] * 3)
        self.assertEqual(args.state_types, [StateType.DSA, StateType.DSA_TAIL])
        self.assertEqual(args.state_layer_ids[0], [9, 10, 11, 12])
        self.assertEqual(args.state_layer_ids[1], [9, 10, 11] * 2 + [12, 12])
        self.assertEqual(args.state_item_lens[0], [32768, 0, 32768, 32768])
        self.assertEqual(args.state_item_lens[1], [1024, 0, 1024] * 2 + [1024, 1024])
        self.assertEqual(args.state_dim_per_tensor, [[512] * 4, []])
        self.assertIsNone(args.dsa_index_k_token_bytes)
        self.assertEqual(
            get_dsa_tail_state_indices(target, 1, 7), [1, 0, 3, 0, 0, 4]
        )
        self.assertEqual(get_dsa_tail_state_indices(target, 1, 8), [])

    def test_empty_layer_shard_keeps_tail_slot_and_can_own_draft(self):
        pool = self._pool(8, 1, layer_shard_rank=1, layer_shard_size=2, **self.KPOOL)
        empty = self._register(pool)
        self.assertEqual(empty.state_types, [StateType.DSA, StateType.DSA_TAIL])
        self.assertEqual(empty.state_layer_ids, [[], []])

        draft = self._pool(0, 1, **self.KPOOL)
        args = self._register(pool, draft)
        self.assertEqual(args.kv_layer_ids, [12])
        self.assertEqual(args.state_types, empty.state_types)
        self.assertEqual(args.state_layer_ids, [[12], [12, 12]])

    @patch("sglang.srt.disaggregation.prefill._is_npu", True)
    @patch("sglang.srt.disaggregation.prefill.get_parallel")
    def test_hybrid_layer_shards_share_one_draft_owner(self, parallel):
        queue = Mock(
            is_mla_backend=True,
            draft_kv_ring=None,
            corrector_context=None,
            corrector_on_wire=False,
        )
        queue.metadata_buffers.get_buf_infos.return_value = ([], [], [])
        queue.scheduler.tp_worker.model_runner.watermark = None
        queue.scheduler.spec_algorithm.is_dflash_family.return_value = False
        queue.scheduler.model_config = SimpleNamespace(
            num_hidden_layers=12,
            hf_text_config=SimpleNamespace(full_attention_layer_ids=[1, 4, 8, 10, 11]),
        )
        # Exercise the real registration entry, stopping before transport creation.
        prefix = "sglang.srt.disaggregation.prefill"
        factory = self.enterContext(patch(f"{prefix}.get_kv_class"))
        self.enterContext(patch(f"{prefix}.get_device"))
        self.enterContext(patch(f"{prefix}.get_disagg"))
        spec = self.enterContext(patch(f"{prefix}.get_spec"))
        spec.return_value.speculative_dflash_draft_kv_ring = False
        draft = self._pool(0, 1)
        for rank, last_pp, start, ids in (
            (0, True, 2, [8, 10]),
            (1, False, 4, [11]),
            (1, True, 4, [11, 12]),
        ):
            with self.subTest(rank=rank, last_pp=last_pp):
                pool = HybridLinearKVPool.__new__(HybridLinearKVPool)
                pool.start_layer, pool.page_size = 8, 128
                pool.use_dsa = pool.use_mla = True
                pool.full_attention_layer_id_mapping = {8: 0, 10: 1, 11: 2}
                pool.mamba_pool = Mock()
                pool.mamba_pool.get_contiguous_buf_infos.return_value = ([], [], [])
                pool.mamba_pool.get_state_layer_ids.return_value = []
                pool.mamba_pool.get_state_dim_per_tensor.return_value = []
                pool.mamba_pool.get_state_slice_outer_counts.return_value = []
                pool.mamba_pool.get_state_conv_shard_groups.return_value = []
                pool.full_kv_pool = self._pool(
                    0, 3, layer_shard_rank=rank, layer_shard_size=2
                )
                queue.token_to_kv_pool = pool
                queue.scheduler.token_to_kv_pool_allocator = SimpleNamespace(
                    storage=None,
                    state=None,
                    get_kvcache=Mock(return_value=pool),
                    window_pool_names=lambda: (),
                )
                queue.draft_token_to_kv_pool = draft if last_pp else None
                parallel.return_value.pp_group.is_last_rank = last_pp
                factory.side_effect = [KVArgs, lambda args, *_: args]
                args = PrefillBootstrapQueue._init_kv_manager(queue)
                self.assertEqual(args.prefill_start_layer, start)
                self.assertEqual(args.kv_layer_ids, ids)
                self.assertEqual(args.state_types, [StateType.MAMBA, StateType.DSA])
                self.assertEqual(args.state_layer_ids[1], ids)

    def test_sharded_target_keeps_replicated_draft_allocation_stride(self):
        with get_parallel().override(attn_dcp_size=2), patch(
            "sglang.srt.layers.dcp.layout._dsa_shards_index_k", True
        ):
            target = self._pool(8, 2, indexer_quant_mode=QUANT_MODE_TOKEN_INT8)
            draft = self._pool(0, 1, page_size=256, dcp_replicated=True)
            args = self._register(target, draft)
        self.assertEqual(args.state_types, [StateType.DSA])
        self.assertEqual(args.state_item_lens[0], [16640, 16640, 65536])
        self.assertEqual(args.state_dim_per_tensor[0], [256, 256, 128])
        layout = args.dsa_index_layout
        self.assertTrue(layout.sharded)
        self.assertEqual(layout.index_page_size, 128)
        self.assertEqual(layout.draft_pages_per_row, 2)
        self.assertEqual(layout.target_token_bytes, (128, 2))
        self.assertEqual(layout.draft_token_bytes, (256, 0))

    def _side(
        self, dcp, sharded, *, page=128, start=0, layers=1, with_draft=True, **options
    ):
        with get_parallel().override(attn_dcp_size=dcp), patch(
            "sglang.srt.layers.dcp.layout._dsa_shards_index_k", sharded
        ):
            target = self._pool(start, layers, page_size=page, **options)
            draft = (
                self._pool(0, 1, page_size=page * dcp, dcp_replicated=dcp > 1)
                if with_draft
                else None
            )
            args = self._register(target, draft)
        # Keep the underlying allocations alive until the transfer is checked.
        return SimpleNamespace(
            target=target, draft=draft, args=args, dcp=dcp, sharded=sharded
        )

    def _connect(self, manager, source, destination, rank=0):
        mgr = object.__new__(manager)
        mgr.kv_args = source.args
        mgr.is_mla_backend, mgr.is_hybrid_mla_backend = True, False
        mgr.pp_size, mgr.attn_tp_size = 2, 2
        mgr.dcp_size = source.dcp
        mgr.dcp_rank = rank if source.dcp > 1 else 0
        mgr.enable_custom_mem_pool = False
        mgr.max_transfer_batch_indices = 0
        mgr.request_status = {17: KVPoll.Transferring}
        mgr.session_lock = threading.Lock()
        mgr.state_strides_validated = set()
        mgr.state_layout_rejections = {}
        mgr.decode_kv_args_table = {}
        mgr._init_dcp_pack_buffers_once = Mock()
        mgr.check_peer_aux_buffer_count = Mock()
        mgr._unblacklist_session = Mock()

        # Feed the real REGISTER frames to Prefill. Ascend uses legacy, while
        # Mooncake uses its existing hv1/tv1 codec.
        decode = object.__new__(manager)
        decode.kv_args = destination.args
        decode.kv_args.engine_rank = rank
        decode.kv_args.aux_data_ptrs = []
        decode.attn_tp_size = mgr.attn_tp_size
        decode.dcp_size, decode.dcp_rank = destination.dcp, rank
        decode.enable_staging = decode.exchange_aux_item_lens = False
        decode.decode_enable_radix_cache = True
        decode.local_ip, decode.rank_port = "decode", 1
        decode.get_session_id = lambda: "decode"
        version = LEGACY_WIRE
        if manager is MooncakeKVManager:
            version = WireVersion(header_ver=1, transport_ver=1)
            mgr._peer_sessions = {}
            mgr.wire_codec = decode.wire_codec = WireCodec(
                transport=TransportId.MOONCAKE,
                versions=manager.supported_versions,
                bodies=manager.wire_bodies,
            )
        frames = decode.build_registration_frames(version=version)
        info = mgr._parse_prefill_inbound(frames)
        self.assertIsInstance(info, KVArgsRegisterInfo)
        writes = Mock(return_value=0)
        attach_mooncake_transport(
            mgr,
            engine_writes(writes),
            kv=source.args.kv_data_ptrs,
            state=source.args.state_data_ptrs,
            sessions=(),
        )
        with patch("sglang.srt.disaggregation.mooncake.conn.is_npu", return_value=True):
            mgr._on_register(info)
        return mgr, info, writes

    @staticmethod
    def _payload(side, page_ids, *, prefill, prefix=0):
        span = side.args.page_size * side.dcp
        slots = torch.cat([torch.arange(i * span, (i + 1) * span) for i in page_ids])
        req = SimpleNamespace(
            kv=SimpleNamespace(req_pool_idx=0),
            extend_end=len(slots),
            origin_input_ids=range(len(slots)),
            disagg_decode_prefix_len=prefix,
        )
        queue = SimpleNamespace(
            kv_manager=SimpleNamespace(kv_args=side.args),
            token_to_kv_pool=side.target,
            token_to_kv_pool_allocator=SimpleNamespace(
                page_size=span, get_kvcache=lambda: side.target
            ),
            req_to_token_pool=SimpleNamespace(req_to_token=slots[None, :]),
        )
        with get_parallel().override(attn_dcp_size=side.dcp), patch(
            "sglang.srt.layers.dcp.layout._dsa_shards_index_k", side.sharded
        ):
            if prefill:
                queue.disagg_prefill_bootstrap_queue = queue
                return _send_state_indices(queue, req, host_indices=False)[1]
            return DecodePreallocQueue.state_transfer_payloads(
                queue, req, total_prefix_len=prefix, seq_len=len(slots)
            )

    def test_equal_dcp_uses_full_draft_rows_and_matching_page_ids(self):
        for manager in (MooncakeKVManager, AscendKVManager):
            for sharded in (True, False):
                with self.subTest(manager=manager, sharded=sharded):
                    self._check_page_transfer(manager, sharded)

    def _check_page_transfer(self, manager, sharded):
        source = self._side(2, sharded, indexer_quant_mode=QUANT_MODE_TOKEN_INT8)
        destination = self._side(2, sharded, indexer_quant_mode=QUANT_MODE_TOKEN_INT8)
        mgr, info, writes = self._connect(manager, source, destination)
        self.assertFalse(info.requires_dcp_relayout)
        self.assertFalse(mgr.state_layout_rejections)
        self.assertEqual(
            info.dst_state_dim_per_tensor, [[256 if sharded else 128, 128]]
        )
        self.assertEqual(info.dst_state_item_lens[0][-1], 65536)
        computer = KvChecksumComputer.for_kv_args(destination.args, torch.device("cpu"))
        self.assertEqual(
            computer._buffers(0, 1)[1], [16640, 65536 if sharded else 32768]
        )
        self.assertEqual(destination.args.state_item_lens[0][-1], 65536)
        # Skip one cached allocator page, then move two non-contiguous pages.
        src = self._payload(source, [3, 1, 2], prefill=True, prefix=256)
        dst = self._payload(destination, [3, 2, 1], prefill=False, prefix=256)
        np.testing.assert_array_equal(src[0], [1, 2] if sharded else [2, 3, 4, 5])
        np.testing.assert_array_equal(dst[0], [2, 1] if sharded else [4, 5, 2, 3])
        req = SimpleNamespace(
            room=17, mooncake_session_id="decode", dst_state_indices=dst
        )
        self.assertEqual(mgr.maybe_send_extra(req, src, None, info), 0)
        expected = []
        for s, d in ((1, 2), (2, 1)):
            for i, size in enumerate(((128 if sharded else 256) * 130, 256 * 256)):
                expected.append(
                    (
                        source.args.state_data_ptrs[0][i] + s * size,
                        destination.args.state_data_ptrs[0][i] + d * size,
                        size,
                    )
                )
        writes.assert_called_once()
        self.assertCountEqual(writes.call_args.args[1], expected)

    def test_replicated_decode_accepts_wider_draft_and_copies_each_physical_page(self):
        source = self._side(1, False)
        destination = self._side(2, False)
        for manager in (MooncakeKVManager, AscendKVManager):
            mgr, info, writes = self._connect(manager, source, destination)
            self.assertFalse(mgr.state_layout_rejections)
            self.assertIsNone(mgr.dsa_index_k_dcp_entries(info))
            self.assertEqual(info.dst_state_item_lens[0][-1], 65536)
            # Another unchecked state can leave the per-send stride check on.
            mgr.state_strides_validated.clear()
            src = self._payload(source, [2, 1], prefill=True)
            dst = self._payload(destination, [2], prefill=False)
            req = SimpleNamespace(
                room=17, mooncake_session_id="decode", dst_state_indices=dst
            )
            self.assertEqual(mgr.maybe_send_extra(req, src, None, info), 0)
            width = 128 * 256
            expected = [
                (base + s * width, remote + d * width, width)
                for base, remote in zip(
                    source.args.state_data_ptrs[0], destination.args.state_data_ptrs[0]
                )
                for s, d in ((2, 4), (1, 5))
            ]
            self.assertCountEqual(writes.call_args.args[1], expected)

    def test_checksum_distinguishes_layer_ids_and_dcp_width(self):
        a = self._side(1, False, start=0, with_draft=False).args
        b = self._side(1, False, start=1, with_draft=False).args
        a.kv_cache_dtype_str = b.kv_cache_dtype_str = "bf16"
        signature = kv_layout_signature(a)
        self.assertNotEqual(signature, kv_layout_signature(b))
        with get_parallel().override(attn_dcp_size=2):
            self.assertNotEqual(signature, kv_layout_signature(a))

    @patch("sglang.srt.disaggregation.mooncake.conn.get_parallel")
    def test_registration_rejects_bad_main_kv_stride_before_copy(self, parallel):
        parallel.return_value.enable_dsa_cache_layer_split = True
        parallel.return_value.enable_kv_cache_sharding = False
        source = self._side(1, False, start=1)
        for manager in (MooncakeKVManager, AscendKVManager):
            for dcp, entry in ((1, 1), (2, 1), (2, 2)):
                with self.subTest(manager=manager, dcp=dcp, entry=entry):
                    destination = self._side(dcp, dcp > 1, layers=2)
                    destination.args.kv_item_lens[entry] += 1
                    mgr, _, writes = self._connect(manager, source, destination)
                    self.assertIn("row bytes", mgr.state_layout_rejections["decode"])
                    writes.assert_not_called()

    def _kpool_side(self, start, layers, *, extra=0, **kwargs):
        options = dict(self.KPOOL, tail_extra_slots=extra)
        target = self._pool(start, layers, **options, **kwargs)
        draft = self._pool(0, 1, **options)
        args = self._register(target, draft)
        args.prefill_start_layer = start
        args.prefill_end_layer = start + layers
        return SimpleNamespace(target=target, draft=draft, args=args, dcp=1)

    def test_layerwise_tail_pairs_components_before_remapping_live_slots(self):
        source = self._kpool_side(2, 2, extra=2)
        destination = self._kpool_side(
            0, 4, skip_topk_layers=[False, False, False, True]
        )
        src = source.args.state_data_ptrs[1]
        dst = destination.args.state_data_ptrs[1]
        # Three live tokens wrap on the source ring. Layer 3 is elided on D.
        req = SimpleNamespace(
            room=17,
            mooncake_session_id="decode",
            dst_state_indices=[None, [0, 0, 3, 0, 0, 4]],
        )
        indices = [None, [1, 4, 2, 0, 1, 6]]
        expected = []
        for s, d in ((0, 2), (2, 6), (4, 8), (5, 9)):
            width = source.args.state_item_lens[1][s] // 6
            expected.append((src[s] + 10 * width, dst[d], 2 * width))
            expected.append((src[s] + 6 * width, dst[d] + 2 * width, width))
        for manager in (MooncakeKVManager, AscendKVManager):
            with self.subTest(manager=manager):
                mgr, info, writes = self._connect(manager, source, destination)
                self.assertFalse(mgr.state_layout_rejections)
                self.assertEqual(mgr.maybe_send_extra(req, indices, None, info), 0)
                self.assertCountEqual(writes.call_args.args[1], expected)

    def test_kpool_rejects_missing_tail_score_before_writing_main_kv(self):
        source = self._kpool_side(0, 1)
        destination = self._kpool_side(0, 1, extra=2)
        mgr, info, writes = self._connect(AscendKVManager, source, destination)
        self.assertFalse(mgr.state_layout_rejections)
        for fields in (info.dst_state_data_ptrs, info.dst_state_item_lens):
            saved = fields[1][-1]
            fields[1][-1] = 0
            mgr._on_register(info)
            self.assertIn("KPool tail", mgr.state_layout_rejections["decode"])
            fields[1][-1] = saved
        writes.assert_not_called()

    def test_bad_registration_does_not_poison_the_next_session(self):
        source = self._side(1, False)
        destination = self._side(2, True)
        mgr, info, writes = self._connect(MooncakeKVManager, source, destination)
        for ptrs in (info.dst_kv_ptrs, info.dst_state_data_ptrs[0]):
            ptr = ptrs[0]
            ptrs[0] = 0
            mgr._on_register(info)
            self.assertIn("missing buffer", mgr.state_layout_rejections["decode"])
            ptrs[0] = ptr

        info.dst_dcp_rank = 2
        mgr._on_register(info)
        self.assertIn("DCP rank", mgr.state_layout_rejections["decode"])
        info.dst_dcp_rank = 0
        mgr._on_register(info)
        self.assertFalse(mgr.state_layout_rejections)
        self.assertIsNotNone(mgr.dsa_index_k_dcp_entries(info))
        writes.assert_not_called()

    def test_duplicate_index_layers_are_rejected_before_pp_pairing(self):
        for manager in (MooncakeKVManager, AscendKVManager):
            for side in ("Prefill", "Decode"):
                with self.subTest(manager=manager, side=side):
                    source = self._side(1, False, start=1, layers=2)
                    destination = self._side(2, True, layers=3)
                    # A duplicate on Decode would bind layer 1 to layer 0's buffer.
                    args = source.args if side == "Prefill" else destination.args
                    ids = args.state_layer_ids[0]
                    ids[0] = ids[1]
                    mgr, _, writes = self._connect(manager, source, destination)
                    self.assertIn(
                        f"{side} DSA index has duplicate layer IDs",
                        mgr.state_layout_rejections.get("decode", ""),
                    )
                    self.assertIsNone(mgr._peers["decode"].dsa_index_plan)
                    writes.assert_not_called()

    def test_registration_rejects_wrong_draft_stride_before_copy(self):
        source = self._side(1, False)
        destination = self._side(2, True)
        destination.args.state_item_lens[0][-1] //= 2
        mgr, _, writes = self._connect(MooncakeKVManager, source, destination)
        self.assertIn("row bytes", mgr.state_layout_rejections["decode"])
        writes.assert_not_called()

    def test_registration_rejects_incompatible_roles_placement_and_format(self):
        source = self._side(2, False)
        for message, spans, draft_count, target_bytes in (
            ("target/draft roles", [128, 128], 0, 32768),
            ("placement", [256, 128], 1, 32768),
            ("row bytes", [128, 128], 1, 16640),
            ("Missing Decode", [], 1, 32768),
            ("target index page spans", [512, 128], 1, 32768),
            ("draft index page span", [128, 256], 1, 32768),
        ):
            with self.subTest(message=message):
                destination = self._side(2, False)
                destination.args.state_dim_per_tensor[0] = spans
                destination.args.num_draft_entries = draft_count
                destination.args.state_item_lens[0][0] = target_bytes
                mgr, _, writes = self._connect(AscendKVManager, source, destination)
                self.assertIn(message, mgr.state_layout_rejections["decode"])
                writes.assert_not_called()

    def test_pp_stage_without_draft_replaces_index_plan_on_reregistration(self):
        source = self._side(1, False, start=1, layers=2, with_draft=False)
        destination = self._side(
            2, True, layers=4, skip_topk_layers=[False, True, False, False]
        )
        mgr, info, writes = self._connect(MooncakeKVManager, source, destination)
        self.assertFalse(mgr.state_layout_rejections)
        target = mgr.dsa_index_k_dcp_entries(info)
        self.assertIsNone(mgr._peers["decode"].dsa_index_plan.draft)
        self.assertEqual(target.src_keys, (mgr._local_keys.state[0][1],))
        self.assertFalse(target.src_ptrs)  # No Index-K space in the NPU pack buffer.
        self.assertEqual(target.dst_keys, (mgr._peers["decode"].keys.state[0][2],))

        # A new registration elides both local layers. Discard the old keys
        # and leave the ordinary state sender disabled for this sharded peer.
        info.dst_state_item_lens[0][2] = 0
        info.dst_state_data_ptrs[0][2] = 0
        with patch("sglang.srt.disaggregation.mooncake.conn.is_npu", return_value=True):
            mgr._on_register(info)
        self.assertFalse(mgr.state_layout_rejections)
        self.assertIsNone(mgr.dsa_index_k_dcp_entries(info))
        req = SimpleNamespace(
            room=17, mooncake_session_id="decode", dst_state_indices=[[]]
        )
        self.assertEqual(mgr.maybe_send_extra(req, [[1, 2]], None, info), 0)
        writes.assert_not_called()

    def test_layerwise_main_kv_pairs_pp_layers_skips_empty_rows_and_sends_draft(self):
        source = self._side(1, False, start=2, layers=2)
        destination = self._side(
            1, False, layers=4, skip_kv_layers=[False, False, True, False]
        )
        for manager in (MooncakeKVManager, AscendKVManager):
            mgr, info, writes = self._connect(manager, source, destination)
            self.assertFalse(mgr.state_layout_rejections)
            rc = mgr.send_kvcache(
                "decode",
                np.array([2], dtype=np.int32),
                info.dst_kv_ptrs,
                np.array([3], dtype=np.int32),
                executor=None,
                dst_layer_ids=info.dst_kv_layer_ids,
                dst_kv_item_lens=info.dst_kv_item_lens,
            )
            self.assertEqual(rc, 0)
            size = 128 * 576 * 2
            self.assertCountEqual(
                writes.call_args.args[1],
                [
                    (
                        source.args.kv_data_ptrs[s] + 2 * size,
                        info.dst_kv_ptrs[d] + 3 * size,
                        size,
                    )
                    for s, d in ((1, 3), (2, 4))
                ],
            )

    def test_layerwise_dcp_routes_target_and_draft_by_page_and_format(self):
        for manager in (MooncakeKVManager, AscendKVManager):
            for width in ((256, 0), (128, 2), (128, 4)):
                for rank in range(2):
                    with self.subTest(manager=manager, width=width, rank=rank):
                        self._check_dcp(manager, width, rank)

    def test_dcp_keeps_draft_when_all_local_target_indices_are_elided(self):
        for manager in (MooncakeKVManager, AscendKVManager):
            with self.subTest(manager=manager):
                self._check_dcp(manager, (128, 2), 1, draft_only=True)

    def _check_dcp(self, manager, width, rank, *, draft_only=False):
        # P owns layers 2 and 3 plus draft layer 12. Layer 2 has no index on D.
        page = 4
        options = {
            (256, 0): {},
            (128, 2): {"indexer_quant_mode": QUANT_MODE_TOKEN_INT8},
            (128, 4): {"dtype": torch.float8_e4m3fn},
        }[width]
        source = self._side(1, False, page=page, start=2, layers=2, **options)
        destination = self._side(
            2,
            True,
            page=page,
            layers=4,
            skip_topk_layers=[False, False, True, draft_only],
            **options,
        )
        mgr, info, writes = self._connect(manager, source, destination, rank)
        self.assertFalse(mgr.state_layout_rejections)
        self.assertEqual(source.args.dsa_index_layout.target_token_bytes, width)
        src = source.args.kv_data_ptrs
        dst = destination.args.kv_data_ptrs
        src_index = source.args.state_data_ptrs[0]
        dst_index = destination.args.state_data_ptrs[0]
        main_bytes = source.args.kv_item_lens[0] // page
        draft_bytes = source.args.kv_item_lens[-1] // page
        index_page = page * sum(width)
        src_pages = np.array([7, 3], dtype=np.int32)
        dst_pages = np.array([5, 9], dtype=np.int32)
        self.assertEqual(
            mgr.send_kvcache_dcp(
                "decode",
                src_pages,
                dst,
                dst_pages,
                dcp_token_item_lens=info.dcp_token_item_lens,
                dst_dcp_size=2,
                dst_dcp_rank=rank,
                src_page_offset=1,
                decode_prefix_len=8,
                num_kv_tokens=6,
                executor=None,
                dst_layer_ids=info.dst_kv_layer_ids,
                dst_kv_item_lens=info.dst_kv_item_lens,
                dsa_index_k=mgr.dsa_index_k_dcp_entries(info),
            ),
            0,
        )
        # Compare byte addresses independently of batching and page coalescing.
        expected = []

        def expect(s, d, n):
            expected.extend((s + j, d + j) for j in range(n))

        for i in range(6):
            logical = page + i
            s = int(src_pages[i // page]) * page + i % page
            v = int(dst_pages[logical // 8]) * 8 + logical % 8
            expect(src[2] + s * draft_bytes, dst[4] + v * draft_bytes, draft_bytes)
            expect(src_index[2] + s * 256, dst_index[4] + v * 256, 256)
            if logical % 2 != rank:
                continue
            d = v // 2
            for p in (0, 1):
                expect(
                    src[p] + s * main_bytes,
                    dst[p + 2] + d * main_bytes,
                    main_bytes,
                )
            if draft_only:
                continue
            for size, base in ((width[0], 0), (width[1], page * width[0])):
                expect(
                    src_index[1] + s // page * index_page + base + s % page * size,
                    dst_index[3] + d // page * index_page + base + d % page * size,
                    size,
                )
        actual = [
            (s + j, d + j)
            for call in writes.call_args_list
            for s, d, n in call.args[1]
            for j in range(n)
        ]
        self.assertCountEqual(actual, expected)
        writes.reset_mock()
        req = SimpleNamespace(
            room=17, mooncake_session_id="decode", dst_state_indices=[[]]
        )
        self.assertEqual(mgr.maybe_send_extra(req, [src_pages], None, info), 0)
        writes.assert_not_called()


class TestNpuIndependentIndexerState(_TransferCase):
    def _manager(self, manager_class, replicated, rank=0):
        mgr = object.__new__(manager_class)
        mgr.kv_args = SimpleNamespace(
            dsa_index_k_replicated_on_decode=replicated,
            state_types=[StateType.DSA],
            state_data_ptrs=[[1_000_000 * (i + 1) for i in range(4)]],
            state_item_lens=[[32768, 32768, 512, 512]],
            state_layer_ids=[[1, 3, 1, 3]],
            state_window_tails=[],
            state_dim_per_tensor=[],
        )
        mgr.state_strides_validated = {"decode"}
        mgr.enable_custom_mem_pool = False
        mgr.max_transfer_batch_indices = 0
        mgr.is_mla_backend, mgr.is_hybrid_mla_backend = False, True
        mgr.pp_size, mgr.attn_tp_size = 2, 1
        mgr.request_status = {17: KVPoll.Transferring}
        info = SimpleNamespace(
            requires_dcp_relayout=True,
            dst_state_data_ptrs=[
                [100_000_000 * (i + 1) + rank * 1_000_000_000 for i in range(8)]
            ],
            dst_state_item_lens=[[32768] * 4 + [512] * 4],
            dst_state_layer_ids=[[0, 1, 2, 3] * 2],
            dst_state_dim_per_tensor=[],
            dst_attn_tp_size=1,
        )
        writes = Mock(return_value=0)
        attach_mooncake_transport(
            mgr,
            engine_writes(writes),
            state=mgr.kv_args.state_data_ptrs,
            peer_state=info.dst_state_data_ptrs,
            sessions=("decode",),
        )
        return mgr, info, writes

    def test_indexer_pages_follow_replication_policy(self):
        source_pages = np.array([2, 3, 6, 7, 8], dtype=np.int32)
        destination_pages = np.array([5, 9, 10, 14, 17], dtype=np.int32)
        cases = (
            (MooncakeKVManager, True, True, 0),
            (MooncakeKVManager, True, True, 1),
            (AscendKVManager, True, True, 0),
            (MooncakeKVManager, False, True, 0),
            (MooncakeKVManager, False, False, 0),
        )
        for manager_class, replicated, relayout, rank in cases:
            with self.subTest(
                manager=manager_class.__name__,
                replicated=replicated,
                relayout=relayout,
                rank=rank,
            ):
                mgr, info, writes = self._manager(manager_class, replicated, rank)
                info.requires_dcp_relayout = relayout
                req = SimpleNamespace(
                    room=17,
                    mooncake_session_id="decode",
                    dst_state_indices=[destination_pages],
                )
                self.assertEqual(
                    mgr.maybe_send_extra(req, [source_pages], None, info), 0
                )
                if not replicated and relayout:
                    writes.assert_not_called()
                    continue
                writes.assert_called_once()
                expected = []
                for i, j in enumerate((1, 3, 5, 7)):
                    width = mgr.kv_args.state_item_lens[0][i]
                    src = mgr.kv_args.state_data_ptrs[0][i]
                    dst = info.dst_state_data_ptrs[0][j]
                    expected += [
                        (src + int(s) * width, dst + int(d) * width, width)
                        for s, d in zip(source_pages, destination_pages)
                    ]
                self.assertCountEqual(writes.call_args.args[1], expected)
                if replicated:
                    self.assertIsNone(mgr.dsa_index_k_dcp_entries(info))

    def _register(self, mgr, info, is_npu):
        with patch(
            "sglang.srt.disaggregation.mooncake.conn.is_npu", return_value=is_npu
        ):
            mgr._on_register(info)

    def test_registration_selects_npu_widths_without_changing_gpu(self):
        for is_npu, layer_ids in ((True, True), (True, False), (False, True)):
            with self.subTest(is_npu=is_npu, layer_ids=layer_ids):
                mgr, _, _ = self._manager(MooncakeKVManager, True)
                mgr.kv_args = SimpleNamespace(
                    kv_item_lens=[32, 16, 32, 16],
                    kv_layer_ids=[1, 1, 7, 7] if layer_ids else [],
                    num_draft_entries=2,
                )
                mgr.dcp_size, mgr.dcp_rank = 1, 0
                mgr.prepare_dcp_token_item_lens = Mock(return_value=[8, 4, 8, 4])
                mgr.get_mla_kv_ptrs_with_pp = Mock(
                    return_value=([], [32, 16, 64, 32], 4)
                )
                mgr._init_dcp_pack_buffers_once = Mock()
                mgr._publish_peer_registration = Mock()
                info = SimpleNamespace(
                    mooncake_session_id="decode",
                    dst_dcp_size=2,
                    dst_dcp_rank=0,
                    dst_kv_layer_ids=[0, 1, 2, 3] * 2 + [7, 7] if layer_ids else [],
                    dst_kv_item_len=32,
                    dst_kv_item_lens=[32] * 4 + [16] * 4 + [64, 32],
                    dst_draft_rows_dcp_collapsed=False,
                )
                self._register(mgr, info, is_npu)
                mgr.prepare_dcp_token_item_lens.assert_called_once_with(
                    [32, 16, 64, 32] if is_npu else [32, 32, None, None],
                    2,
                    draft_rows_collapsed=False,
                )
                mgr._init_dcp_pack_buffers_once.assert_called_once_with(
                    2, include_draft=True
                )
                mgr._publish_peer_registration.assert_called_once_with("decode", info)


if __name__ == "__main__":
    unittest.main()
