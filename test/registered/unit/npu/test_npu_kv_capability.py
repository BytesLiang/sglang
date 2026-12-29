"""CPU-only tests for the Ascend DSA KV cache capability and its consumers.

Covers the startup rejection, the MLA KV cache dim selector, the NPU MLA pool
layout and PD layer ids, the indexer sizer, and the INT8 KV write/read and
indexer paths. NPU extension modules are stubbed; no operator runs.
"""

import sys
import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

# Loaded before the torch_npu mock below: importing transformers runs
# accelerate's find_spec("torch_npu"), which fails on a mock without __spec__.
import sglang.srt.hf_transformers  # noqa: F401
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=6, suite="extra-a-test-npu")

for _name in (
    "torch_npu",
    "sgl_kernel_npu",
    "sgl_kernel_npu.operators",
    "sgl_kernel_npu.operators.attention",
):
    sys.modules.setdefault(_name, MagicMock(name=_name))
import sglang.srt.utils as _utils
from sglang.srt.utils import device as _device_utils

_real_is_npu = _device_utils.is_npu
_real_utils_is_npu = _utils.is_npu
_device_utils.is_npu = lambda: False
_utils.is_npu = _device_utils.is_npu
try:
    from sglang.srt.hardware_backend.npu import kv_capability, memory_pool_npu
    from sglang.srt.hardware_backend.npu.attention.ascend_backend import (
        AscendAttnBackend,
        ForwardMetadata,
    )
    from sglang.srt.hardware_backend.npu.attention.mla_preprocess import (
        NPUFusedMLAPreprocess,
    )
    from sglang.srt.hardware_backend.npu.dsa_cache_layer_split import (
        LayerSplitNPUDSATokenToKVPoolV2,
    )
    from sglang.srt.hardware_backend.npu.kv_capability import resolve_kv_capability
    from sglang.srt.hardware_backend.npu.memory_pool_npu import (
        NPUDSATokenToKVPoolV2,
        NPUIndexKeyCache,
        NPUMLATokenToKVPool,
        NPUMLATokenToKVPoolV2,
    )
    from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload import (
        config as sparse_kv_config,
    )
    from sglang.srt.layers.attention.dsa import dsa_npu_indexer, kpool_plan
    from sglang.srt.layers.attention.dsa.dsa_npu_indexer import DSANPUIndexerMixin
    from sglang.srt.layers.quantization.modelslim.schemes.modelslim_kv_cache import (
        ModelSlimKVCacheLayout,
    )
    from sglang.srt.mem_cache import kv_cache_configurator
    from sglang.srt.mem_cache.kv_cache_configurator import (
        KVCacheConfigurator,
        calculate_mla_kv_cache_dim,
    )
    from sglang.srt.mem_cache.kv_cache_dtype import (
        QUANT_MODE_TOKEN_INT8,
        configure_kv_cache_dtype,
        resolve_indexer_quant_mode,
    )
    from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool, KVWriteLoc
    from sglang.srt.model_executor import pool_configurator
    from sglang.srt.model_executor.pool_configurator import DefaultPoolConfigurator
    from sglang.srt.runtime_context import get_context
finally:
    _device_utils.is_npu = _real_is_npu
    _utils.is_npu = _real_utils_is_npu

A2_SOC = "Ascend910B3"
FP8 = torch.float8_e4m3fn
KV_LORA_RANK = 512
QK_ROPE_HEAD_DIM = 64
INDEX_HEAD_DIM = 128
# 512 one-byte latent values + 4 FP32 tile scales + 64 BF16 rope values.
PACKED_KV_CACHE_DIM = 656
INT8 = torch.int8


def _model_config(arch):
    return SimpleNamespace(
        hf_config=SimpleNamespace(architectures=[arch], index_topk=2048)
    )


class _NpuPatchedTestCase(CustomTestCase):
    def _use_npu(self, *, arch35: bool):
        """Patch the SoC probes behind resolve_npu_kv_capability."""
        for p in (
            patch(
                "sglang.srt.hardware_backend.npu.utils.is_npu_arch35",
                return_value=arch35,
            ),
            patch.object(kv_capability, "_get_npu_soc_name", return_value=A2_SOC),
        ):
            p.start()
            self.addCleanup(p.stop)


class TestResolveKvCapability(CustomTestCase):
    def test_only_e4m3_on_arch35_is_packed(self):
        """Other dtypes, one-byte e5m2 included, keep the unpacked layout."""
        for dtype in (torch.bfloat16, torch.float16, torch.float8_e5m2):
            for is_arch35 in (True, False):
                with self.subTest(dtype=dtype, is_arch35=is_arch35):
                    cap = resolve_kv_capability(
                        kv_cache_dtype=dtype, is_arch35=is_arch35, soc_name="x"
                    )
                    self.assertTrue(cap.supported)
                    self.assertFalse(cap.main_kv_packed)
                    self.assertFalse(cap.indexer_quant)
                    self.assertEqual(cap.indexer_kv_dtype, dtype)


class TestMlaKvCacheDim(CustomTestCase):
    def setUp(self):
        super().setUp()
        kernel = SimpleNamespace(
            dsa_prefill_backend="flashmla_kv", dsa_decode_backend="flashmla_kv"
        )
        for p in (
            patch.object(kv_cache_configurator, "is_deepseek_dsa", return_value=True),
            patch.object(
                kv_cache_configurator,
                "get_disagg",
                return_value=SimpleNamespace(disaggregation_mode="null"),
            ),
            patch.object(
                kv_cache_configurator,
                "get_exec",
                return_value=SimpleNamespace(kernel=kernel),
            ),
            patch.object(kv_cache_configurator, "_is_hip", False),
        ):
            p.start()
            self.addCleanup(p.stop)
        self.model_config = SimpleNamespace(
            hf_config=None,
            kv_lora_rank=KV_LORA_RANK,
            qk_rope_head_dim=QK_ROPE_HEAD_DIM,
        )

    def _dim(self, dtype):
        return calculate_mla_kv_cache_dim(
            model_config=self.model_config, kv_cache_dtype=dtype
        )

    def test_packed_row_width_follows_the_dtype(self):
        """The packed record is the one-byte quantized dtype's row width."""
        self.assertEqual(self._dim(FP8), PACKED_KV_CACHE_DIM)
        self.assertEqual(self._dim(INT8), PACKED_KV_CACHE_DIM)
        self.assertEqual(self._dim(torch.float8_e5m2), 576)
        self.assertEqual(self._dim(torch.bfloat16), 576)


def _build_pool(
    dtype,
    *,
    arch35=True,
    start_layer=0,
    layer_num=2,
    index_head_dim=INDEX_HEAD_DIM,
    indexer_layer_ids=None,
    dcp_size=1,
    qk_rope_head_dim=QK_ROPE_HEAD_DIM,
    kv_cache_dim=PACKED_KV_CACHE_DIM,
    **kwargs,
):
    capability = resolve_kv_capability(
        kv_cache_dtype=dtype, is_arch35=arch35, soc_name="x"
    )
    parallel = SimpleNamespace(attn_dcp_size=dcp_size, attn_dcp_rank=0)
    with (
        # The INT8 indexer recipe checks the memory config for HiCache.
        get_context().override_server_args(enable_hierarchical_cache=False),
        patch.object(memory_pool_npu, "get_parallel", return_value=parallel),
        patch.object(memory_pool_npu, "is_npu_arch35", return_value=arch35),
    ):
        return NPUMLATokenToKVPool(
            16,
            page_size=4,
            dtype=dtype,
            kv_lora_rank=KV_LORA_RANK,
            qk_rope_head_dim=qk_rope_head_dim,
            layer_num=layer_num,
            device="cpu",
            enable_memory_saver=False,
            index_head_dim=index_head_dim,
            index_size=16 * dcp_size,
            start_layer=start_layer,
            end_layer=start_layer + layer_num,
            indexer_layer_ids=indexer_layer_ids,
            kv_cache_dim=kv_cache_dim if capability.main_kv_packed else None,
            kv_capability=capability,
            **kwargs,
        )


def _scatter_rows(cache, indices, updates, *, impl):
    if cache.dtype == FP8:
        # CPU index_copy_ has no FP8 kernel.
        cache, updates = cache.view(torch.uint8), updates.view(torch.uint8)
    cache.index_copy_(0, indices.flatten().long(), updates)


class TestLayerwiseMlaPool(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.enterContext(patch("sglang.srt.mem_cache.memory_pool._is_npu", True))
        self.enterContext(memory_pool_npu.get_parallel().override(attn_dcp_size=1))

        def gather_rows(kv_buffer, loc, latent, rope):
            rows = kv_buffer.index_select(0, loc.long())
            latent_width = latent.shape[-1]
            latent.copy_(rows[..., :latent_width])
            if rope is not None:
                rope.copy_(rows[..., latent_width:])

        self.enterContext(
            patch(
                "sglang.srt.mem_cache.memory_pool.get_mla_kv_buffer_triton",
                new=gather_rows,
            )
        )
        self.enterContext(
            patch.object(
                memory_pool_npu, "scatter_nd_update_", new=_scatter_rows, create=True
            )
        )

    @staticmethod
    def _pool(
        dtype,
        *,
        pool_cls=NPUMLATokenToKVPoolV2,
        size=384,
        page_size=128,
        layer_num=3,
        qk_rope_head_dim=64,
        **kwargs,
    ):
        if issubclass(pool_cls, NPUDSATokenToKVPoolV2):
            kwargs.setdefault("index_head_dim", INDEX_HEAD_DIM)
        return pool_cls(
            size=size,
            page_size=page_size,
            dtype=dtype,
            kv_lora_rank=512,
            qk_rope_head_dim=qk_rope_head_dim,
            layer_num=layer_num,
            start_layer=8,
            end_layer=8 + layer_num,
            device="cpu",
            enable_memory_saver=False,
            **kwargs,
        )

    def test_plain_rows_use_parent_allocation_and_layer_addresses(self):
        for dtype in (torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                pool = self._pool(dtype)
                self.assertEqual(pool.model_layer_ids, (8, 9, 10))
                self.assertEqual(pool.get_kv_size_bytes(), 3 * 589824)
                self.assertEqual(
                    pool.data_ptrs.tolist(), [buf.data_ptr() for buf in pool.kv_buffer]
                )
                key, value = pool.get_kv_buffer(10)
                self.assertEqual(key.shape, (512, 1, 576))
                self.assertEqual(value.stride(0), 576)
                value[511].fill_(1)
                self.assertTrue(key[511, :, :512].eq(1).all())
                self.assertFalse(key[511, :, 512:].any())
                self.assertFalse(pool.get_key_buffer(8)[511].any())

    def test_bf16_v2_shared_topk_and_index_page_views(self):
        # A nonzero layer offset catches use of global IDs as local mask indices.
        pool = self._pool(
            torch.bfloat16,
            pool_cls=NPUDSATokenToKVPoolV2,
            skip_topk_layers=[False, True, False],
        )
        self.assertEqual(pool.get_index_k_buffer(9).shape[0], 0)
        self.assertEqual(pool.get_kv_size_bytes(), 512 * (3 * 1152 + 2 * 256))
        slots = torch.tensor([255, 256])
        keys = torch.arange(256, dtype=torch.bfloat16).view(2, 128)
        pool.set_index_k_buffer(10, slots, keys)
        pages = pool.get_index_k_buffer(10)
        self.assertEqual(pages.shape, (4, 128, 1, 128))
        torch.testing.assert_close(pages[[1, 2], [127, 0], 0], keys)

    def test_gather_physical_slots_waits_for_selected_layer(self):
        layer = SimpleNamespace(layer_id=8)
        slots = torch.tensor([511, 128, 131, 128], dtype=torch.int32)
        for pool_cls, dtype in (
            (NPUMLATokenToKVPoolV2, torch.bfloat16),
            (NPUDSATokenToKVPoolV2, torch.float16),
        ):
            with self.subTest(pool_cls=pool_cls, dtype=dtype):
                pool = self._pool(dtype, pool_cls=pool_cls)
                source = torch.arange(3 * 576).reshape(3, 1, 576).to(dtype)
                pool.kv_buffer[2][[511, 128, 131]] = source
                pool.layer_transfer_counter = MagicMock()
                latent, rope = pool.get_mla_kv_buffer(
                    layer, slots, dst_dtype=torch.float32, layer_id_override=10
                )
                pool.layer_transfer_counter.wait_until.assert_called_once_with(2)
                expected = source[[0, 1, 2, 1]].float()
                torch.testing.assert_close(latent, expected[..., :512])
                torch.testing.assert_close(rope, expected[..., 512:])
                self.assertTrue(latent.is_contiguous())
                self.assertTrue(rope.is_contiguous())

    def test_gather_empty_slots(self):
        layer = SimpleNamespace(layer_id=9)
        for width in (64, 0):
            with self.subTest(width=width):
                pool = self._pool(torch.bfloat16, qk_rope_head_dim=width)
                latent, rope = pool.get_mla_kv_buffer(
                    layer, torch.empty(0, dtype=torch.int64)
                )
                self.assertEqual(latent.shape, (0, 1, 512))
                self.assertEqual(latent.dtype, torch.bfloat16)
                if width:
                    self.assertEqual(rope.shape, (0, 1, width))
                else:
                    self.assertIsNone(rope)

    def test_gather_without_rope_returns_independent_latent_rows(self):
        pool = self._pool(torch.bfloat16, qk_rope_head_dim=0)
        pool.kv_buffer[1][131].fill_(7)
        latent, rope = pool.get_mla_kv_buffer(
            SimpleNamespace(layer_id=9), torch.tensor([131, 131])
        )
        self.assertEqual(latent.shape, (2, 1, 512))
        self.assertEqual(latent.dtype, torch.bfloat16)
        self.assertIsNone(rope)
        latent[0].zero_()
        self.assertTrue(latent[1].eq(7).all())
        self.assertTrue(pool.kv_buffer[1][131].eq(7).all())

    def _check_encoded_mla_write(self, pool, layer, source, expected):
        slots = torch.tensor([511, 128], dtype=torch.int32)
        loc = KVWriteLoc(slots, physical=True)
        pool.requires_physical_write_loc = True
        latent, rope = source.split([512, 64], -1)
        pool.set_mla_kv_buffer(
            layer, KVWriteLoc(slots[:0], physical=True), latent[:0], rope[:0]
        )
        pool.set_mla_kv_buffer(layer, loc, latent, rope, layer_id_override=10)
        rows = pool.kv_buffer[2].view(torch.uint8)
        torch.testing.assert_close(rows[slots], expected)
        self.assertFalse(pool.kv_buffer[0].view(torch.uint8).any())

        # The whole-row setter cannot encode a mixed-dtype or packed record.
        error = AssertionError if pool.dsa_kv_cache_store_fp8 else NotImplementedError
        with self.assertRaises(error):
            pool.set_kv_buffer(layer, loc, source, None)
        with self.assertRaisesRegex(ValueError, "separate RoPE"):
            pool.set_mla_kv_buffer(layer, loc, source, None)
        self.assertFalse(pool.kv_buffer[0].view(torch.uint8).any())

    def test_c8_writes_place_tile_scales_after_bf16_rope(self):
        source = torch.arange(2 * 576).reshape(2, 1, 576).remainder(13).float()
        scales = torch.arange(1, 9, dtype=torch.float32)

        def quantize(blocks, *, dst_type):
            self.assertEqual(blocks.shape, (8, 128))
            return (blocks + 1).to(dst_type), scales

        for dtype in (INT8, FP8):
            with (
                self.subTest(dtype=dtype),
                patch.object(memory_pool_npu, "dynamic_quant", quantize, create=True),
            ):
                pool = self._pool(
                    dtype,
                    pool_cls=NPUDSATokenToKVPoolV2,
                    kv_capability=resolve_kv_capability(
                        kv_cache_dtype=dtype, is_arch35=dtype == FP8, soc_name="test"
                    ),
                )
                expected = torch.empty(2, 1, PACKED_KV_CACHE_DIM, dtype=torch.uint8)
                expected[..., :512].view(dtype).copy_(source[..., :512] + 1)
                expected[..., 512:640].view(torch.bfloat16).copy_(source[..., 512:])
                expected[..., 640:].view(torch.float32).copy_(scales.view(2, 1, 4))
                self._check_encoded_mla_write(
                    pool, SimpleNamespace(layer_id=8), source, expected
                )

    def test_modelslim_writes_use_layer_scale_and_preserve_bf16_rope(self):
        layout = ModelSlimKVCacheLayout(
            layout="mla_fp8",
            key_head_dim=512,
            value_head_dim=64,
            local_kv_heads=1,
            key_dtype=FP8,
            value_dtype=torch.bfloat16,
        )
        pool = self._pool(FP8, modelslim_cache_layout=layout)
        source = torch.arange(2 * 576).reshape(2, 1, 576).float() / 128
        scheme = SimpleNamespace(
            quantize_cache=lambda k, v: ((k * 2).to(FP8), v.bfloat16(), None)
        )
        expected = torch.empty(2, 1, 640, dtype=torch.uint8)
        expected[..., :512].view(FP8).copy_(source[..., :512] * 2)
        expected[..., 512:].view(torch.bfloat16).copy_(source[..., 512:])
        self._check_encoded_mla_write(
            pool, SimpleNamespace(layer_id=8, scheme=scheme), source, expected
        )
        # Without a scheme, cast each field to its storage dtype without scaling.
        expected[..., :512].view(FP8).copy_(source[..., :512])
        self._check_encoded_mla_write(
            pool, SimpleNamespace(layer_id=8, scheme=None), source, expected
        )
        pool.set_mla_kv_buffer(
            SimpleNamespace(layer_id=8),
            KVWriteLoc(torch.tensor([128, 129]), physical=True),
            source[..., :512].to(FP8),
            source[..., 512:].bfloat16(),
        )
        torch.testing.assert_close(pool.kv_buffer[0][128:130], expected)

    def test_whole_and_split_writes_round_trip_physical_slots(self):
        layer = SimpleNamespace(layer_id=8)
        slots = torch.tensor([511, 128, 131], dtype=torch.int32)
        source = torch.arange(3 * 576, dtype=torch.float32).reshape(3, 1, 576)
        for pool_cls in (
            NPUMLATokenToKVPoolV2,
            NPUDSATokenToKVPoolV2,
        ):
            for dtype in (torch.bfloat16, torch.float16):
                with self.subTest(pool_cls=pool_cls, dtype=dtype):
                    pool = self._pool(dtype, pool_cls=pool_cls)
                    # The MLA whole-row contract ignores the generic V argument.
                    pool.set_kv_buffer(layer, slots, source, source[..., :512])
                    pool.set_mla_kv_buffer(
                        layer,
                        KVWriteLoc(slots, physical=True),
                        source[..., :512],
                        source[..., 512:],
                        layer_id_override=10,
                    )
                    expected = torch.zeros_like(pool.kv_buffer[0])
                    expected[slots] = source.to(dtype)
                    for layer_id in (8, 10):
                        self.assertTrue(
                            torch.equal(pool.get_key_buffer(layer_id), expected)
                        )
                        latent, rope = pool.get_mla_kv_buffer(
                            layer, slots, layer_id_override=layer_id
                        )
                        self.assertTrue(
                            torch.equal(torch.cat((latent, rope), -1), source.to(dtype))
                        )
                    self.assertFalse(pool.kv_buffer[1].any())

    def test_dsa_index_pages_match_the_recipe(self):
        for dtype, mode, width, key_dtype, scale_dtype, page_bytes in (
            (torch.bfloat16, None, 576, torch.bfloat16, None, 32768),
            (torch.bfloat16, QUANT_MODE_TOKEN_INT8, 576, INT8, torch.float16, 16640),
            (INT8, None, 656, INT8, torch.float16, 16640),
            (FP8, None, 656, FP8, torch.float32, 16896),
        ):
            with self.subTest(dtype=dtype, mode=mode):
                pool = self._pool(
                    dtype,
                    pool_cls=NPUDSATokenToKVPoolV2,
                    indexer_quant_mode=mode,
                    kv_capability=resolve_kv_capability(
                        kv_cache_dtype=dtype, is_arch35=dtype == FP8, soc_name="test"
                    ),
                    skip_topk_layers=[False, True, False],
                )
                self.assertIsInstance(pool.index_key_cache, NPUIndexKeyCache)
                self.assertIsNone(pool._compress_tail_k)
                self.assertIsNone(pool._compress_tail_score)
                self.assertEqual(pool.index_k_store_dtype, key_dtype)
                self.assertEqual(pool.index_k_scale_dtype, scale_dtype)
                self.assertEqual(pool.indexer_quant, key_dtype in (INT8, FP8))
                self.assertEqual(pool.indexer_kv_store_int8, key_dtype == INT8)
                self.assertEqual(
                    pool.indexer_hadamard_128 is not None, pool.indexer_quant
                )
                self.assertEqual(
                    pool.index_key_bytes_per_token, INDEX_HEAD_DIM * key_dtype.itemsize
                )
                self.assertEqual(pool.index_bytes_per_token, page_bytes // 128)
                self.assertEqual(pool.get_key_buffer(9).shape, (512, 1, width))
                self.assertEqual(
                    [tuple(buf.shape) for buf in pool.index_key_cache.buffer],
                    [(4, page_bytes), (0, page_bytes), (4, page_bytes)],
                )
                self.assertEqual(
                    pool.get_kv_size_bytes(),
                    3 * 512 * width * dtype.itemsize + 8 * page_bytes,
                )
                ptrs, lengths, items = pool.get_state_buf_infos()
                self.assertEqual(
                    ptrs, [buffer.data_ptr() for buffer in pool.index_key_cache.buffer]
                )
                self.assertEqual(lengths, [4 * page_bytes, 0, 4 * page_bytes])
                self.assertEqual(items, [page_bytes, 0, page_bytes])
                pool.layer_transfer_counter = MagicMock()
                keys, scales = pool.index_key_cache.get_page_views(10)
                pool.layer_transfer_counter.wait_until.assert_called_once_with(2)
                pages = pool.index_key_cache.buffer[2]
                self.assertEqual(keys.shape, (4, 128, 1, 128))
                self.assertEqual(keys.dtype, key_dtype)
                self.assertEqual(keys.data_ptr(), pages.data_ptr())
                self.assertEqual(keys.stride(0) * keys.element_size(), page_bytes)
                if scale_dtype is None:
                    self.assertIsNone(scales)
                else:
                    self.assertEqual(scales.shape, (4, 128, 1))
                    self.assertEqual(scales.dtype, scale_dtype)
                    self.assertEqual(scales.data_ptr(), pages.data_ptr() + 16384)
                    self.assertEqual(
                        scales.stride(0) * scales.element_size(), page_bytes
                    )

    def test_dsa_index_writes_preserve_other_page_bytes(self):
        loc = torch.tensor([511, 128, 131], dtype=torch.int32)
        for dtype in (torch.bfloat16, INT8, FP8):
            with self.subTest(dtype=dtype):
                pool = self._pool(
                    dtype,
                    pool_cls=NPUDSATokenToKVPoolV2,
                    kv_capability=resolve_kv_capability(
                        kv_cache_dtype=dtype, is_arch35=dtype == FP8, soc_name="test"
                    ),
                )
                cache = pool.index_key_cache
                pages = cache.buffer[1].fill_(0xA5)
                expected = pages.clone()
                keys = torch.arange(384).reshape(3, 128).to(dtype)
                scales = None
                if pool.index_k_scale_dtype is None:
                    pool.set_index_k_buffer(9, loc, keys)
                else:
                    scales = torch.tensor([1, 2, 3], dtype=pool.index_k_scale_dtype)
                    pool.set_index_k_scale_buffer(9, loc, keys[:, None], scales)
                for i, (p, u) in enumerate(((3, 127), (1, 0), (1, 3))):
                    width = 128 * keys.element_size()
                    expected[p, u * width : (u + 1) * width] = keys[i].view(torch.uint8)
                    if scales is not None:
                        start = 16384 + u * scales.element_size()
                        expected[p, start : start + scales.element_size()] = scales[
                            i : i + 1
                        ].view(torch.uint8)
                self.assertTrue(torch.equal(pages, expected))

    def test_dsa_bad_index_writes_leave_both_fields_untouched(self):
        cache = self._pool(
            torch.bfloat16,
            pool_cls=NPUDSATokenToKVPoolV2,
            indexer_quant_mode=QUANT_MODE_TOKEN_INT8,
        ).index_key_cache
        loc = torch.tensor([128, 131])
        keys = torch.ones(2, 128, dtype=INT8)
        scales = torch.ones(2, 1, dtype=torch.float16)
        with self.assertRaises(ValueError):
            cache.store_key(8, loc, keys)
        for k, s in (
            (keys, None),
            (keys, scales.float()),
            (keys, scales[:1]),
            (keys.float(), scales),
            (keys.T, scales),
        ):
            with self.assertRaises(ValueError):
                cache.store_quantized(8, loc, k, s)
        self.assertFalse(cache.buffer[0].any())

    def test_dsa_index_and_tails_share_allocation_mask(self):
        for skip, pages, rows in ((None, 4, 3), ([True] * 3, 0, 0)):
            with self.subTest(skip=skip):
                pool = self._pool(
                    torch.bfloat16,
                    pool_cls=NPUDSATokenToKVPoolV2,
                    size=1536,
                    page_size=512,
                    index_kpool=4,
                    index_kpool_compress=True,
                    max_running_requests=2,
                    skip_topk_layers=skip,
                    indexer_quant_mode=QUANT_MODE_TOKEN_INT8,
                )
                self.assertEqual(pool.index_k_scale_dtype, torch.float16)
                self.assertEqual(
                    [buf.shape for buf in pool.index_key_cache.buffer],
                    [(pages, 16640)] * 3,
                )
                for layer_id in (8, 9, 10):
                    for buf in pool.get_compress_tail_buffers(layer_id):
                        self.assertEqual(buf.shape, (rows, 4, 128))

    def test_dsa_hadamard_on_rank_without_local_index_pages(self):
        # Rank 0 owns the first layer, but rank 1 also transforms its queries.
        for skip_first in (False, True):
            with self.subTest(skip_first=skip_first):
                pool = self._pool(
                    torch.bfloat16,
                    pool_cls=LayerSplitNPUDSATokenToKVPoolV2,
                    layer_shard_rank=1,
                    layer_shard_size=2,
                    skip_topk_layers=[skip_first, True, True],
                    indexer_quant_mode=QUANT_MODE_TOKEN_INT8,
                )
                self.assertFalse(any(b.numel() for b in pool.index_key_cache.buffer))
                h = pool.indexer_hadamard_128
                if skip_first:
                    self.assertIsNone(h)
                    continue
                self.assertEqual(h.shape, (INDEX_HEAD_DIM, INDEX_HEAD_DIM))
                self.assertEqual(h.dtype, torch.bfloat16)
                self.assertEqual(h.device, pool.index_key_cache.buffer[0].device)
                # Applying the same rotation to Q and K preserves their dot product.
                h = h.float()
                torch.testing.assert_close(
                    h @ h.T, torch.eye(INDEX_HEAD_DIM), atol=1e-3, rtol=0
                )

    def test_dsa_shard_intersects_index_layers_with_ownership(self):
        # One 128-key page per 512 tokens, plus a single padding page per layer.
        for rank, capacity, pages in (
            (0, None, [4, 0, 0]),
            (0, 1536, [4, 0, 0]),
            (0, 2048, [5, 0, 0]),
            (1, None, [0, 0, 0]),
        ):
            with self.subTest(rank=rank, index_size=capacity):
                pool = self._pool(
                    torch.bfloat16,
                    pool_cls=LayerSplitNPUDSATokenToKVPoolV2,
                    layer_shard_rank=rank,
                    layer_shard_size=2,
                    skip_topk_layers=[False, True, True],
                    size=1536,
                    index_size=capacity,
                    page_size=512,
                    index_kpool=4,
                    index_kpool_compress=True,
                    max_running_requests=3,
                )
                self.assertEqual(
                    [b.shape[0] for b in pool.index_key_cache.buffer], pages
                )
                _, lengths, items = pool.index_key_cache.state_buf_infos()
                self.assertEqual(lengths, [n * 32768 for n in pages])
                self.assertEqual(items, [32768 if n else 0 for n in pages])
                owned = slice(0, 2) if rank == 0 else slice(2, 3)
                self.assertEqual(
                    pool.get_state_buf_infos()[1:], (lengths[owned], items[owned])
                )
                tail_sizes = [1024 if n else 0 for n in pages[owned]]
                self.assertEqual(pool.get_compress_tail_buf_infos()[2], tail_sizes * 2)
                for i, count in enumerate(pages):
                    for tail in pool.get_compress_tail_buffers(8 + i):
                        self.assertEqual(tail.shape[0], 4 if count else 0)
                self.assertEqual(pool.kv_buffer[1].shape[0], 2048 if rank == 0 else 0)

    def test_dsa_kpool_quantized_pages_match_across_pool_types(self):
        # Cross the final page boundary and write the last allocated slot.
        loc = torch.tensor([383, 384, 511])
        for dtype, mode, page_bytes in (
            (torch.bfloat16, QUANT_MODE_TOKEN_INT8, 16640),
            (FP8, None, 16896),
        ):
            with self.subTest(dtype=dtype):
                kwargs = dict(
                    size=1536,
                    page_size=512,
                    index_kpool=4,
                    index_kpool_compress=True,
                    max_running_requests=3,
                    tail_extra_slots=2,
                    indexer_quant_mode=mode,
                    kv_capability=resolve_kv_capability(
                        kv_cache_dtype=dtype, is_arch35=dtype == FP8, soc_name="test"
                    ),
                )
                plain = self._pool(dtype, pool_cls=NPUDSATokenToKVPoolV2, **kwargs)
                shard = self._pool(
                    dtype,
                    pool_cls=LayerSplitNPUDSATokenToKVPoolV2,
                    layer_shard_rank=1,
                    layer_shard_size=2,
                    index_size=1536,
                    **kwargs,
                )
                keys = torch.arange(384).reshape(3, 128).to(plain.index_k_store_dtype)
                scales = torch.tensor([1, 2, 3], dtype=plain.index_k_scale_dtype)
                for pool in (plain, shard):
                    pool.set_index_k_scale_buffer(10, loc, keys, scales)
                pages = shard.index_key_cache.buffer[2]
                self.assertEqual(pages.shape, (4, page_bytes))
                self.assertTrue(torch.equal(pages, plain.index_key_cache.buffer[2]))
                _, lengths, items = shard.get_state_buf_infos()
                self.assertEqual(lengths, [4 * page_bytes])
                self.assertEqual(items, [page_bytes])
                self.assertEqual(shard.get_state_layer_ids(), [10])
                self.assertEqual(shard.get_kv_layer_ids(), [10])
                self.assertEqual(shard.layer_shard_start, 10)
                # Only the owner has request tails. Both scratch buffers are persistent.
                self.assertEqual(
                    shard.get_kv_size_bytes(),
                    2 * (shard.kv_buffer[2].nbytes + 4 * page_bytes) + 12288,
                )

    @staticmethod
    def _kpool_plan(seq_len, extend_len):
        # Allocator pages [3, 1] expanded to four 128-token blocks each.
        table = torch.tensor([[12, 13, 14, 15, 4, 5, 6, 7]])
        cpu = kpool_plan._KPoolCpuPlan()
        kpool_plan._append_compress_rows(cpu, 4, 1, [extend_len], [seq_len], [2])
        tensor = torch.tensor

        def cpu_tensor(*args, pin_memory=False, **kwargs):
            return tensor(*args, **kwargs)

        with patch.object(torch, "tensor", cpu_tensor):
            return kpool_plan._kpool_plan_to_npu(cpu, table, 4, 128)

    def test_dsa_kpool_uses_resolved_group_rows_and_token_slots(self):
        pool = self._pool(
            torch.bfloat16,
            pool_cls=NPUDSATokenToKVPoolV2,
            size=1536,
            page_size=512,
            layer_num=1,
            index_kpool=4,
            index_kpool_compress=True,
            max_running_requests=3,
        )
        loc = self._kpool_plan(523, 523).writes.write_loc
        self.assertEqual(loc.numel(), 130)
        self.assertEqual(loc[-3:].tolist(), [511, 128, 129])
        keys = torch.arange(1, 131, dtype=torch.bfloat16)[:, None].expand(-1, 128)
        pool.index_key_cache.store_key(8, loc, keys)
        slots = torch.tensor([2044, 2045, 2046, 2047, 512, 513, 514, 515])
        rows = torch.ones(8, 1, 576, dtype=torch.bfloat16)
        pool.set_kv_buffer(SimpleNamespace(layer_id=8), slots, rows, None)
        pages, _ = pool.index_key_cache.get_page_views(8)
        self.assertTrue(torch.equal(pages[3, :, 0], keys[:128]))
        self.assertTrue(torch.equal(pages[1, :2, 0], keys[128:]))
        self.assertFalse(pages[1, 2:].any())
        self.assertTrue(torch.equal(pool.get_key_buffer(8)[slots], rows))

    def test_dsa_kpool_short_index_pages_preserve_adjacent_scales(self):
        # 32 INT8 keys have 64 bytes of scales, only half a key row.
        pool = self._pool(
            torch.bfloat16,
            pool_cls=NPUDSATokenToKVPoolV2,
            page_size=128,
            index_kpool=4,
            index_kpool_compress=True,
            indexer_quant_mode=QUANT_MODE_TOKEN_INT8,
            max_running_requests=1,
        )
        keys, scales = pool.index_key_cache.get_page_views(8)
        loc = torch.tensor([31, 32, 64])
        values = torch.arange(384).reshape(3, 128).to(INT8)
        descales = torch.tensor([1, 2, 3], dtype=torch.float16)
        pool.set_index_k_scale_buffer(8, loc, values, descales)
        expected_keys = torch.zeros_like(keys)
        expected_scales = torch.zeros_like(scales)
        expected_keys[[0, 1, 2], [31, 0, 0], 0] = values
        expected_scales[[0, 1, 2], [31, 0, 0], 0] = descales
        self.assertTrue(torch.equal(keys, expected_keys))
        self.assertTrue(torch.equal(scales, expected_scales))

    def test_dsa_kpool_rejects_token_move_before_modifying_main_kv(self):
        pool = self._pool(
            torch.bfloat16,
            pool_cls=NPUDSATokenToKVPoolV2,
            size=1536,
            page_size=512,
            index_kpool=4,
            index_kpool_compress=True,
            max_running_requests=1,
        )
        pool.get_key_buffer(8)[512].fill_(1)
        with self.assertRaisesRegex(ValueError, "regrouping"):
            pool.move_kv_cache(torch.tensor([1024]), torch.tensor([512]))
        self.assertFalse(pool.get_key_buffer(8)[1024].any())

    def test_dsa_kpool_tails_wrap_by_request_and_skip_shared_topk(self):
        pool = self._pool(
            torch.bfloat16,
            pool_cls=NPUDSATokenToKVPoolV2,
            page_size=512,
            size=1536,
            index_kpool=4,
            index_kpool_compress=True,
            indexer_quant_mode=QUANT_MODE_TOKEN_INT8,
            max_running_requests=3,
            tail_extra_slots=2,
            skip_topk_layers=[False, True, False],
        )
        self.assertEqual(pool.index_key_cache.buffer[1].shape[0], 0)
        for buf in pool.get_compress_tail_buffers(9):
            self.assertEqual(buf.shape, (0, 6, 128))
        key = torch.arange(1, 4, dtype=torch.bfloat16)[:, None].expand(-1, 128)
        plan = self._kpool_plan(523, 523)
        pool.set_compress_tail_for_request(
            8,
            plan.tails.req[0],
            key,
            -key,
            plan.tails.n_write[0].item(),
            plan.tails.dst_logical_start[0].item(),
        )
        tails = pool.get_compress_tail_buffers(8)
        for buf, values in zip(tails, (key, -key)):
            self.assertEqual(buf.dtype, torch.bfloat16)
            self.assertEqual(buf.shape, (4, 6, 128))
            expected = torch.zeros_like(buf)
            expected[2, [4, 5, 0]] = values
            self.assertTrue(torch.equal(buf, expected))
        # One more token completes the pending group without a new tail.
        next_plan = self._kpool_plan(524, 1)
        self.assertEqual(next_plan.writes.n_from_tail.tolist(), [3])
        self.assertEqual(next_plan.writes.write_loc.tolist(), [130])
        self.assertTrue(next_plan.tails.is_empty)
        pooled = torch.full((1, 128), 7, dtype=INT8)
        scale = torch.tensor([0.5], dtype=torch.float16)
        pool.set_index_k_scale_buffer(8, next_plan.writes.write_loc, pooled, scale)
        keys, scales = pool.index_key_cache.get_page_views(8)
        self.assertTrue(torch.equal(keys[1, 2], pooled))
        self.assertTrue(torch.equal(scales[1, 2], scale))
        pool.set_compress_tail_for_request(8, plan.tails.req[0], key, -key, 0, 524)
        self.assertTrue(torch.equal(tails[0][2, [4, 5, 0]], key))

    def test_dsa_tail_export_accounting_and_release(self):
        pool = self._pool(
            torch.bfloat16,
            pool_cls=NPUDSATokenToKVPoolV2,
            size=1536,
            page_size=512,
            index_kpool=4,
            index_kpool_compress=True,
            max_running_requests=3,
            tail_extra_slots=2,
            skip_topk_layers=[False, True, False],
            indexer_quant_mode=QUANT_MODE_TOKEN_INT8,
        )
        ptrs, lengths, items = pool.get_compress_tail_buf_infos()
        self.assertEqual(
            ptrs,
            [b.data_ptr() for b in pool._compress_tail_k + pool._compress_tail_score],
        )
        self.assertEqual(items, [1536, 0, 1536] * 2)
        self.assertEqual(lengths, [6144, 0, 6144] * 2)
        expected = 3 * 2048 * 576 * 2 + 2 * (4 * 16640 + 12288)
        self.assertEqual(pool.get_kv_size_bytes(), expected)
        self.assertEqual(pool.mem_usage * 2**30, expected)
        storage = [
            weakref.ref(t)
            for t in (
                *pool.kv_buffer,
                pool.data_ptrs,
                *pool.index_key_cache.buffer,
                *pool._compress_tail_k,
                *pool._compress_tail_score,
            )
        ]
        pool._clear_buffers()
        self.assertTrue(all(ref() is None for ref in storage))
        self.assertEqual(pool.mem_usage, 0)

    def test_dsa_offload_reports_only_index_storage(self):
        pool = self._pool(
            torch.bfloat16,
            pool_cls=NPUDSATokenToKVPoolV2,
            enable_sparsity_driven_kv_offload=True,
        )
        self.assertEqual(pool.kv_buffer, [])
        self.assertEqual(
            [b.shape for b in pool.index_key_cache.buffer], [(4, 32768)] * 3
        )
        self.assertEqual(pool.get_kv_size_bytes(), 3 * 4 * 32768)

    def test_dsa_kpool_keeps_global_index_capacity(self):
        with memory_pool_npu.get_parallel().override(attn_dcp_size=2):
            for draft, size in ((False, 1536), (True, 3072)):
                pool = self._pool(
                    torch.bfloat16,
                    pool_cls=NPUDSATokenToKVPoolV2,
                    size=size,
                    page_size=1024 if draft else 512,
                    layer_num=1,
                    dcp_replicated=draft,
                    index_kpool=4,
                    index_kpool_compress=True,
                    indexer_quant_mode=QUANT_MODE_TOKEN_INT8,
                    max_running_requests=3,
                )
                self.assertEqual(pool.kv_buffer[0].shape[0], 4096 if draft else 2048)
                self.assertEqual(pool.index_buf_size, 3072 if draft else 3072 + 512)
                self.assertEqual(pool.index_page_size, 128)
                self.assertEqual(
                    pool.index_key_cache.buffer[0].shape,
                    (4, 33280) if draft else (8, 16640),
                )
                self.assertEqual(
                    pool.get_index_k_with_scale_buffer(8).shape, (8, 16640)
                )
                slots = torch.tensor([127, 128, 255, 256])
                keys = torch.arange(512).view(4, 128).to(INT8)
                scales = torch.arange(1, 5, dtype=torch.float16)
                pool.index_key_cache.store_quantized(8, slots, keys, scales)
                key_pages, scale_pages = pool.index_key_cache.get_page_views(8)
                page, offset = slots // 128, slots % 128
                torch.testing.assert_close(key_pages[page, offset, 0], keys)
                torch.testing.assert_close(scale_pages[page, offset, 0], scales)

    def test_dsa_dcp_expands_only_local_index_capacity(self):
        with memory_pool_npu.get_parallel().override(attn_dcp_size=2):
            for draft, size, capacity, pages in (
                (False, 384, None, 8),
                (True, 768, None, 8),
                (False, 384, 512, 6),
                (True, 768, 512, 6),
            ):
                with self.subTest(draft=draft, capacity=capacity):
                    pool = self._pool(
                        torch.bfloat16,
                        pool_cls=NPUDSATokenToKVPoolV2,
                        size=size,
                        page_size=256 if draft else 128,
                        dcp_replicated=draft,
                        layer_num=1,
                        index_size=capacity,
                    )
                    self.assertEqual(
                        pool.index_key_cache.buffer[0].shape[0],
                        pages // 2 if draft else pages,
                    )
                    self.assertEqual(
                        pool.get_index_k_with_scale_buffer(8).shape[0], pages
                    )

    def test_dsa_rejects_invalid_geometry_before_cache_creation(self):
        with patch.object(
            NPUDSATokenToKVPoolV2, "_create_index_key_cache"
        ) as factory:
            for kwargs in (
                dict(index_head_dim=64),
                dict(page_size=0),
                dict(index_kpool=0),
                dict(index_kpool=3),
                dict(index_kpool=4),
                dict(index_kpool=4, index_kpool_compress=True),
                dict(
                    index_kpool=4,
                    index_kpool_compress=True,
                    max_running_requests=3,
                    index_size=384 + 1,
                ),
                dict(
                    index_kpool=4,
                    index_kpool_compress=True,
                    max_running_requests=3,
                    tail_extra_slots=-1,
                ),
                dict(use_fp4_indexer=True),
            ):
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                    self._pool(
                        torch.bfloat16, pool_cls=NPUDSATokenToKVPoolV2, **kwargs
                    )
            factory.assert_not_called()

    def test_dsa_kpool_local_writes_skip_unallocated_layers(self):
        pool = self._pool(
            torch.bfloat16,
            pool_cls=LayerSplitNPUDSATokenToKVPoolV2,
            layer_shard_rank=0,
            layer_shard_size=2,
            skip_topk_layers=[False, True, False],
            size=1536,
            page_size=512,
            index_kpool=4,
            index_kpool_compress=True,
            max_running_requests=3,
        )
        cache = pool.index_key_cache
        loc = torch.tensor([127, 128])
        keys = torch.ones(2, 128, dtype=torch.bfloat16)
        # Layer 9 reuses TopK, layer 10 belongs to rank 1.
        for layer_id in (9, 10):
            cache.store_key(layer_id, loc, keys)
            self.assertIsNone(cache.get_local_page_views(layer_id))
            for buf in pool.get_compress_tail_buffers(layer_id):
                self.assertEqual(buf.shape[0], 0)
        for buf in pool.get_compress_tail_buffers(8):
            self.assertFalse(buf.any())
        self.assertFalse(cache.buffer[0].any())
        self.assertEqual([b.shape[0] for b in cache.buffer], [4, 0, 0])
        local_keys, scales = cache.get_local_page_views(8)
        self.assertIsNone(scales)
        cache.store_key(8, loc, keys)
        self.assertTrue(torch.equal(local_keys[[0, 1], [127, 0], 0], keys))

    def test_dsa_kpool_local_views_write_through_across_pages(self):
        pool = self._pool(
            torch.bfloat16,
            pool_cls=NPUDSATokenToKVPoolV2,
            size=1536,
            page_size=512,
            index_kpool=4,
            index_kpool_compress=True,
            indexer_quant_mode=QUANT_MODE_TOKEN_INT8,
            max_running_requests=3,
        )
        cache = pool.index_key_cache
        # A read may resolve to a broadcast copy. Writes must stay owner-local.
        remote = torch.zeros_like(cache.buffer[2])
        pool.layer_transfer_counter = MagicMock()
        with patch.object(cache, "get_buffer", return_value=remote):
            keys, scales = cache.get_local_page_views(10)
            pool.layer_transfer_counter.wait_until.assert_called_once_with(2)
            keys[0, 127].fill_(7)
            keys[1, 0].fill_(8)
            scales[0, 127].fill_(0.5)
            scales[1, 0].fill_(0.25)
            read_keys, read_scales = cache.get_page_views(10)
            self.assertFalse(read_keys.any())
            self.assertFalse(read_scales.any())
        expected = torch.tensor([7, 8], dtype=INT8)[:, None].expand(2, 128)
        descales = torch.tensor([0.5, 0.25], dtype=torch.float16)
        loc = torch.tensor([127, 128])
        cache.store_quantized(8, loc, expected, descales)
        self.assertTrue(torch.equal(cache.buffer[2], cache.buffer[0]))
        # A negative local index would silently overwrite layer 10.
        with self.assertRaises(IndexError):
            cache.store_quantized(7, loc, -expected, descales)
        self.assertTrue(torch.equal(cache.buffer[2], cache.buffer[0]))

    def test_dsa_kpool_tail_writes_wrap_and_preserve_other_request_rows(self):
        pool = self._pool(
            torch.bfloat16,
            pool_cls=NPUDSATokenToKVPoolV2,
            size=1536,
            page_size=512,
            index_kpool=4,
            index_kpool_compress=True,
            tail_extra_slots=2,
            max_running_requests=3,
            skip_topk_layers=[False, True, False],
        )
        # The unfinished group spans columns 4, 5, 0 of the six-slot ring.
        rings = pool.get_compress_tail_buffers(8)
        for buf in rings:
            buf[2, 1:3].fill_(98)
        key = torch.arange(1, 4, dtype=torch.bfloat16)[:, None].expand(-1, 128)
        for length, chunk in ((522, key[:2]), (523, key[2:])):
            tail = self._kpool_plan(length, len(chunk)).tails
            pool.set_compress_tail_for_request(
                8,
                tail.req[0],
                chunk,
                -chunk,
                len(chunk),
                tail.dst_logical_start[0].item(),
            )
        for buf, expected in zip(rings, (key, -key)):
            self.assertTrue(torch.equal(buf[2, [4, 5, 0]], expected))
            self.assertTrue(buf[2, 1:3].eq(98).all())
        for buf in rings:
            buf[2].zero_()
        pool.set_compress_tail_for_request(8, 2, key[2:], -key[2:], 1, 0)
        pool.set_compress_tail_for_request(8, 1, key, -key, 3, 520)
        for buf, expected in zip(rings, (key, -key)):
            self.assertTrue(torch.equal(buf[1, [4, 5, 0]], expected))
            self.assertTrue(torch.equal(buf[2, :1], expected[2:]))

    def test_write_without_rope_uses_draft_capacity_and_validates_locations(self):
        pool = self._pool(
            torch.float16,
            size=768,
            page_size=256,
            dcp_replicated=True,
            qk_rope_head_dim=0,
        )
        layer = SimpleNamespace(layer_id=9)
        pool.requires_physical_write_loc = True
        slots = torch.tensor([1023])
        latent = torch.ones(1, 512)
        for setter in (pool.set_kv_buffer, pool.set_mla_kv_buffer):
            with self.assertRaisesRegex(ValueError, "not marked physical"):
                setter(layer, KVWriteLoc(slots), latent, None)
            setter(layer, KVWriteLoc(slots[:0], physical=True), latent[:0], None)
            with envs.SGLANG_ENABLE_ASYNC_ASSERT.override(True):
                setter(layer, KVWriteLoc(slots, physical=True), latent, None)
                for invalid in (-1, 1024):
                    with self.assertRaisesRegex(RuntimeError, r"buffer \(MLA\)"):
                        setter(
                            layer,
                            KVWriteLoc(torch.tensor([invalid]), physical=True),
                            latent,
                            None,
                        )
            self.assertTrue(pool.kv_buffer[1][1023].eq(1).all())
            self.assertFalse(pool.kv_buffer[1][:-1].any())
            pool.kv_buffer[1].zero_()

    def test_bad_write_inputs_leave_rows_untouched(self):
        pool = self._pool(torch.bfloat16)
        layer = SimpleNamespace(layer_id=8)
        slots = torch.tensor([128, 131])
        latent = torch.ones(2, 1, 512)
        with self.assertRaises(RuntimeError):
            pool.set_kv_buffer(layer, slots, latent, None)
        with self.assertRaises(RuntimeError):
            pool.set_mla_kv_buffer(layer, slots, latent, torch.ones(1, 1, 64))
        self.assertFalse(pool.kv_buffer[0].any())
        self.assertFalse(pool.kv_buffer[-1].any())

    def test_ascend_scatter_writes_one_combined_row_per_slot(self):
        layer = SimpleNamespace(layer_id=8)
        loc = torch.tensor([0, 511])
        rows = torch.ones(2, 1, 576, dtype=torch.float16)
        for arch35, impl in ((False, "ascendc"), (True, "auto")):
            with (
                self.subTest(arch35=arch35),
                patch.object(memory_pool_npu, "is_npu_arch35", return_value=arch35),
                patch.object(memory_pool_npu, "scatter_nd_update_") as scatter,
            ):
                pool = self._pool(torch.float16)
                pool.set_kv_buffer(layer, loc, rows, None)
                pool.set_mla_kv_buffer(layer, loc, rows[..., :512], rows[..., 512:])
                self.assertEqual(scatter.call_count, 2)
                self.assertEqual(
                    scatter.call_args_list[0].args[2].data_ptr(), rows.data_ptr()
                )
                for call in scatter.call_args_list:
                    dst, indices, updates = call.args
                    self.assertIs(dst, pool.kv_buffer[0])
                    self.assertTrue(torch.equal(indices, loc[:, None]))
                    self.assertTrue(torch.equal(updates, rows))
                    self.assertEqual(call.kwargs["impl"], impl)

    def test_modelslim_uses_byte_width_before_allocating_draft_rows(self):
        layout = ModelSlimKVCacheLayout(
            layout="mla_fp8",
            key_head_dim=512,
            value_head_dim=64,
            local_kv_heads=1,
            key_dtype=FP8,
            value_dtype=torch.bfloat16,
        )
        pool = self._pool(
            FP8,
            size=768,
            page_size=256,
            dcp_replicated=True,
            modelslim_cache_layout=layout,
        )
        rows = pool.kv_buffer[0]
        self.assertEqual(rows.dtype, torch.uint8)
        self.assertEqual(rows.shape, (1024, 1, 640))
        self.assertEqual(rows[..., 512:].view(torch.bfloat16).shape[-1], 64)
        self.assertEqual(pool.get_kv_size_bytes(), 3 * 1024 * 640)
        (info,) = pool.get_device_pool_infos()
        info.buffer_info.validate(layer_ids=info.layer_ids)
        self.assertFalse(info.buffer_info.packed_fp8)
        self.assertEqual(info.buffer_info.dtype, torch.uint8)
        self.assertIs(info.buffer_info.buffers[0], rows)
        self.assertIsNone(info.buffer_info.scales)
        pool.layer_transfer_counter = MagicMock()
        key, latent = pool.get_kv_buffer(8)
        self.assertEqual(
            pool.layer_transfer_counter.wait_until.call_args_list,
            [unittest.mock.call(0)] * 2,
        )
        rope = key[..., 512:].view(torch.bfloat16)
        self.assertEqual((latent.dtype, rope.dtype), (FP8, torch.bfloat16))
        self.assertEqual((latent.stride(0), rope.stride(0)), (640, 320))
        self.assertEqual(key.shape, (1024, 1, 640))
        self.assertEqual(latent.shape, (1024, 1, 512))
        self.assertEqual(latent.data_ptr(), rows.data_ptr())
        latent[1023].view(torch.uint8).fill_(72)
        rope[1023].fill_(1)
        self.assertTrue(rows[1023, :, :512].eq(72).all())
        self.assertTrue(rows[1023, :, 512:].view(torch.bfloat16).eq(1).all())
        _, lengths, pages = pool.get_contiguous_buf_infos()
        self.assertEqual(lengths, [1024 * 640] * 3)
        self.assertEqual(pages, [256 * 640] * 3)

    def test_modelslim_field_views_follow_layout_dtypes(self):
        layout = ModelSlimKVCacheLayout(
            layout="mla_fp8",
            key_head_dim=512,
            value_head_dim=64,
            local_kv_heads=1,
            key_dtype=torch.float16,
            value_dtype=torch.float32,
        )
        pool = self._pool(layout.key_dtype, modelslim_cache_layout=layout)
        rows = pool.kv_buffer[0]
        self.assertEqual(rows.shape, (512, 1, 1280))
        key = pool.get_key_buffer(8)
        latent = key[..., :512]
        rope = key[..., 512:].view(layout.value_dtype)
        self.assertEqual(latent.shape, (512, 1, 512))
        self.assertEqual(rope.shape, (512, 1, 64))
        self.assertEqual(
            (latent.dtype, rope.dtype), (layout.key_dtype, layout.value_dtype)
        )
        self.assertEqual((latent.stride(0), rope.stride(0)), (640, 320))
        self.assertEqual(pool.get_key_buffer(8).data_ptr(), rows.data_ptr())
        self.assertEqual(pool.get_value_buffer(8).data_ptr(), rows.data_ptr())
        latent[131].fill_(2)
        rope[131].fill_(3)
        self.assertTrue(rows[131, :, :1024].view(layout.key_dtype).eq(2).all())
        self.assertTrue(rows[131, :, 1024:].view(layout.value_dtype).eq(3).all())
        with self.assertRaisesRegex(ValueError, "matching key dtype"):
            self._pool(torch.bfloat16, modelslim_cache_layout=layout)

    def test_generic_mla_only_packs_fp8_dsa_with_explicit_width(self):
        for dtype, use_dsa, width, packed in (
            (INT8, True, 656, False),
            (torch.bfloat16, True, 656, False),
            (FP8, True, 656, True),
            (FP8, False, 656, False),
            (FP8, True, None, False),
        ):
            with self.subTest(dtype=dtype, use_dsa=use_dsa, width=width):
                pool = self._pool(
                    dtype,
                    pool_cls=memory_pool_npu.MLATokenToKVPool,
                    use_dsa=use_dsa,
                    override_kv_cache_dim=width,
                    layer_num=1,
                )
                self.assertEqual(pool.dsa_kv_cache_store_fp8, packed)
                self.assertEqual(pool.kv_buffer[0].shape[-1], 656 if packed else 576)

    def test_npu_dsa_packing_uses_capability_without_platform_detection(self):
        cap = resolve_kv_capability(
            kv_cache_dtype=INT8, is_arch35=False, soc_name="test"
        )
        with patch("sglang.srt.mem_cache.memory_pool._is_npu", False):
            pool = self._pool(
                INT8,
                pool_cls=NPUDSATokenToKVPoolV2,
                kv_capability=cap,
                page_size=64,
                layer_num=1,
            )
        self.assertTrue(pool.dsa_kv_cache_store_fp8)
        self.assertEqual(pool.kv_buffer[0].shape[-1], 656)

    def test_c8_rejects_unpacked_width(self):
        for dtype in (FP8, INT8):
            with self.subTest(dtype=dtype), self.assertRaisesRegex(
                ValueError, "kv_cache_dim=656"
            ):
                self._pool(
                    dtype,
                    pool_cls=NPUDSATokenToKVPoolV2,
                    kv_cache_dim=576,
                    kv_capability=resolve_kv_capability(
                        kv_cache_dtype=dtype, is_arch35=dtype == FP8, soc_name="test"
                    ),
                )

    def test_c8_exposes_packed_rows_and_latent_value(self):
        for dtype in (FP8, INT8):
            cap = resolve_kv_capability(
                kv_cache_dtype=dtype, is_arch35=dtype == FP8, soc_name="test"
            )
            for rope_dim, scale_offset in ((64, 640), (0, 512)):
                with self.subTest(dtype=dtype, rope_dim=rope_dim):
                    pool = self._pool(
                        dtype,
                        pool_cls=NPUDSATokenToKVPoolV2,
                        kv_capability=cap,
                        qk_rope_head_dim=rope_dim,
                        kv_cache_dim=656 if rope_dim else None,
                    )
                    self.assertTrue(pool.dsa_kv_cache_store_fp8)
                    pool.layer_transfer_counter = MagicMock()
                    key, value = pool.get_kv_buffer(9)
                    self.assertEqual(
                        pool.layer_transfer_counter.wait_until.call_args_list,
                        [unittest.mock.call(1)] * 2,
                    )
                    self.assertIs(key, pool.kv_buffer[1])
                    self.assertEqual(key.dtype, dtype)
                    self.assertIs(pool.get_key_buffer(9), key)
                    self.assertEqual(value.shape, (512, 1, 512))
                    self.assertEqual(value.dtype, dtype)
                    self.assertEqual(value.data_ptr(), key.data_ptr())
                    scales = torch.arange(1, 5, dtype=torch.float32)
                    key[131, 0, -16:].view(torch.float32).copy_(scales)
                    raw = key.view(torch.uint8).flatten()
                    width = scale_offset + 16
                    start = 131 * width + scale_offset
                    self.assertTrue(
                        torch.equal(raw[start : start + 16], scales.view(torch.uint8))
                    )
                    ptrs, lengths, pages = pool.get_contiguous_buf_infos()
                    self.assertEqual(ptrs, pool.data_ptrs.tolist())
                    self.assertEqual(lengths, [512 * width] * 3)
                    self.assertEqual(pages, [128 * width] * 3)
                    index_bytes = sum(b.nbytes for b in pool.index_key_cache.buffer)
                    expected_bytes = sum(lengths) + index_bytes
                    self.assertEqual(pool.get_kv_size_bytes(), expected_bytes)
                    self.assertEqual(pool.mem_usage * 2**30, expected_bytes)

    def test_dsa_shard_empty_index_write_refreshes_remote_pages(self):
        """A peer with no updates must still receive the owner's next broadcast."""
        cp = SimpleNamespace(ranks=[0, 1], device_group=object())
        self.enterContext(memory_pool_npu.get_parallel().override(attn_cp_group=cp))

        def broadcast(tensor, src, group, async_op):
            # Replay the owner's broadcasts on the peer in issue order.
            if rank == src:
                payloads.append(tensor.clone())
            else:
                tensor.copy_(payloads.pop(0))
            return SimpleNamespace(wait=lambda: None)

        self.enterContext(patch.object(torch.distributed, "broadcast", broadcast))
        for mode in (None, QUANT_MODE_TOKEN_INT8):
            with self.subTest(mode=mode):
                payloads = []
                for rank in (0, 1):
                    pool = self._pool(
                        torch.bfloat16,
                        pool_cls=LayerSplitNPUDSATokenToKVPoolV2,
                        layer_shard_rank=rank,
                        layer_shard_size=2,
                        indexer_quant_mode=mode,
                    )
                    cache = pool.index_key_cache
                    n = 1 if rank == 0 else 0
                    loc = torch.tensor([3])[:n]
                    keys = torch.full((n, 128), 7, dtype=pool.index_k_store_dtype)
                    if mode is None:
                        cache.get_page_views(8)
                        pool.set_index_k_buffer(8, loc, keys)
                    else:
                        payload_count = len(payloads)
                        pool.prefetch_index_k_buffer(8)
                        self.assertEqual(len(payloads), payload_count)
                        scales = torch.full((n,), 0.5, dtype=torch.float16)
                        pool.set_index_k_scale_buffer(8, loc, keys, scales)
                    k, s = cache.get_page_views(8)
                    self.assertTrue(k[0, 3].eq(7).all())
                    if mode is not None:
                        self.assertEqual(s[0, 3].item(), 0.5)
                self.assertFalse(payloads)

    def test_dsa_shard_rejects_kv_sharing(self):
        with self.assertRaisesRegex(
            ValueError, "Layer sharding is incompatible with KV sharing"
        ):
            self._pool(
                torch.bfloat16,
                pool_cls=LayerSplitNPUDSATokenToKVPoolV2,
                layer_shard_rank=1,
                layer_shard_size=2,
                skip_kv_layers=[True, False, False],
            )

    def test_dsa_shard_gathered_mla_writes_preserve_prefix_on_both_ranks(self):
        """A delayed prefix copy must finish before either rank patches new slots."""
        cp = SimpleNamespace(ranks=[2, 5], device_group=object())
        self.enterContext(memory_pool_npu.get_parallel().override(attn_cp_group=cp))
        owner, peer = [
            self._pool(
                torch.bfloat16,
                pool_cls=LayerSplitNPUDSATokenToKVPoolV2,
                layer_shard_rank=rank,
                layer_shard_size=2,
            )
            for rank in range(2)
        ]
        layer = SimpleNamespace(layer_id=10)
        slots = torch.tensor([255, 128, 3, 4])
        rows = torch.arange(4 * 576, dtype=torch.bfloat16).view(4, 1, 576)

        def write(pool, selection, **flags):
            pool.set_mla_kv_buffer(
                layer,
                KVWriteLoc(slots[selection], physical=True),
                rows[selection, :, :512],
                rows[selection, :, 512:],
                layer_id_override=8,
                **flags,
            )

        # Snapshot the owner's pre-write bytes. Deliver them only on wait().
        def broadcast(tensor, src, group, async_op):
            self.assertEqual(src, 2)
            self.assertEqual(tensor.shape, (256, 1, 1152))
            snapshot = owner.kv_buffer[0][:256].view(torch.uint8).clone()
            return SimpleNamespace(wait=lambda: tensor.copy_(snapshot))

        transfers = self.enterContext(
            patch.object(torch.distributed, "broadcast", side_effect=broadcast)
        )
        for pool in (owner, peer):
            write(pool, slice(0, 1), cp_gathered_full=True)
            torch.testing.assert_close(pool.get_key_buffer(8)[slots[:1]], rows[:1])
            write(pool, slice(1, 2), cp_gathered_chunk=True)
            torch.testing.assert_close(pool.get_key_buffer(8)[slots[:2]], rows[:2])
        transfers.assert_not_called()
        self.assertEqual(peer.kv_buffer[0].shape[0], 0)

        # An ordinary write invalidates the copy. Prefetch before patching it.
        for pool in (owner, peer):
            write(pool, slice(2, 3))
            pool.prefetch_kv_buffer(8, used_bound=256)
        self.assertEqual(transfers.call_count, 2)
        for pool in (owner, peer):
            write(pool, slice(3, 4), cp_gathered_chunk=True)
            torch.testing.assert_close(pool.get_key_buffer(8)[slots], rows)
        self.assertEqual(transfers.call_count, 2)

    def test_dsa_shard_prefetch_bounds_include_whole_pooled_index_pages(self):
        cp = SimpleNamespace(ranks=[0, 1], device_group=object())
        self.enterContext(memory_pool_npu.get_parallel().override(attn_cp_group=cp))
        for rank in (0, 1):
            # Each 128-token page carries 32 BF16 keys.
            for bound, rows, pages in (
                (128, 128, 1),
                (129, 129, 2),
                (0, 512, 4),
                (-1, 512, 4),
                (513, 512, 4),
                (None, 512, 4),
            ):
                with self.subTest(rank=rank, bound=bound), patch.object(
                    torch.distributed, "broadcast"
                ) as broadcast:
                    pool = self._pool(
                        torch.bfloat16,
                        pool_cls=LayerSplitNPUDSATokenToKVPoolV2,
                        layer_shard_rank=rank,
                        layer_shard_size=2,
                        skip_topk_layers=[False, True, True],
                        index_kpool=4,
                        index_kpool_compress=True,
                        max_running_requests=2,
                    )
                    # The owner needs no remote index scratch but still broadcasts.
                    self.assertEqual(pool.remote_index_buffer is None, rank == 0)
                    pool.prefetch_kv_buffer(8, used_bound=bound)
                    pool.prefetch_index_k_buffer(8, used_bound=bound)
                    kv, index = [call.args[0] for call in broadcast.call_args_list]
                    self.assertEqual(kv.nbytes, rows * 1152)
                    self.assertEqual(index.nbytes, pages * 32 * 128 * 2)

    def test_dsa_shard_gathered_index_chunk_completes_prefetched_pages(self):
        cp = SimpleNamespace(ranks=[0, 1], device_group=object())
        self.enterContext(memory_pool_npu.get_parallel().override(attn_cp_group=cp))
        owner, peer = [
            self._pool(
                torch.bfloat16,
                pool_cls=LayerSplitNPUDSATokenToKVPoolV2,
                layer_shard_rank=rank,
                layer_shard_size=2,
            )
            for rank in range(2)
        ]
        keys = torch.arange(3 * 128, dtype=torch.bfloat16).view(3, 128)
        slots = torch.tensor([128, 3, 256])
        owner.set_index_k_buffer(8, slots[:1], keys[:1])

        def broadcast(tensor, src, group, async_op):
            self.assertEqual(tensor.shape[0], 2)
            snapshot = owner.index_key_cache.buffer[0][:2].clone()
            return SimpleNamespace(wait=lambda: tensor.copy_(snapshot))

        with patch.object(torch.distributed, "broadcast", side_effect=broadcast) as tx:
            for pool in (owner, peer):
                pool.prefetch_index_k_buffer(8, used_bound=129)
                pool.prefetch_index_k_buffer(8, used_bound=128)
            for pool in (owner, peer):
                pool.set_index_k_buffer(8, slots[1:], keys[1:], cp_gathered_chunk=True)
                pages = pool.get_index_k_buffer(8)
                torch.testing.assert_close(pages.view(-1, 128)[slots], keys)
            self.assertEqual(tx.call_count, 2)

    def test_dsa_shard_ordinary_write_discards_partial_prefetch(self):
        cp = SimpleNamespace(ranks=[0, 1], device_group=object())
        self.enterContext(memory_pool_npu.get_parallel().override(attn_cp_group=cp))
        pool = self._pool(
            torch.bfloat16,
            pool_cls=LayerSplitNPUDSATokenToKVPoolV2,
            layer_shard_rank=1,
            layer_shard_size=2,
        )
        sizes = []

        def broadcast(tensor, src, group, async_op):
            sizes.append(tensor.shape[0])
            return SimpleNamespace(wait=lambda: tensor.fill_(len(sizes)))

        with patch.object(torch.distributed, "broadcast", broadcast):
            pool.prefetch_kv_buffer(8, used_bound=129)
            # An ordinary write invalidates the pending prefix on every rank.
            pool.set_mla_kv_buffer(
                SimpleNamespace(layer_id=8),
                torch.tensor([129]),
                torch.ones(1, 1, 512),
                torch.ones(1, 1, 64),
            )
            self.assertTrue(pool.get_key_buffer(8).view(torch.uint8).eq(2).all())
            self.assertEqual(sizes, [129, 512])

    def test_dsa_shard_chunk_without_prefix_needs_owner_broadcast(self):
        cp = SimpleNamespace(ranks=[2, 5], device_group=object())
        self.enterContext(memory_pool_npu.get_parallel().override(attn_cp_group=cp))
        pool = self._pool(
            torch.bfloat16,
            pool_cls=LayerSplitNPUDSATokenToKVPoolV2,
            layer_shard_rank=1,
            layer_shard_size=2,
        )
        layer = SimpleNamespace(layer_id=8)
        loc = torch.tensor([1])
        latent, rope = torch.ones(1, 1, 512), torch.ones(1, 1, 64)
        pool.set_mla_kv_buffer(layer, loc, latent, rope, cp_gathered_chunk=True)
        with patch.object(torch.distributed, "broadcast") as broadcast:
            broadcast.return_value.wait.side_effect = (
                lambda: pool.remote_kv_buffer.fill_(7)
            )
            self.assertTrue(pool.get_key_buffer(8)[2].eq(7).all())
            broadcast.assert_called_once()

    def test_dsa_shard_broadcast_waits_and_invalidates_on_write(self):
        pool = self._pool(
            torch.bfloat16,
            pool_cls=LayerSplitNPUDSATokenToKVPoolV2,
            layer_shard_rank=1,
            layer_shard_size=2,
            skip_topk_layers=[False, True, False],
        )
        cp = SimpleNamespace(ranks=[2, 5], device_group=object())
        self.enterContext(memory_pool_npu.get_parallel().override(attn_cp_group=cp))
        transfers = []

        def broadcast(tensor, src, group, async_op):
            self.assertIs(group, cp.device_group)
            self.assertTrue(async_op)
            value = len(transfers) + 1

            def wait():
                if src == 2:
                    tensor.fill_(value)
                transfers.append(-src)

            transfers.append(src)
            return SimpleNamespace(wait=wait)

        self.enterContext(patch.object(torch.distributed, "broadcast", broadcast))
        pool.prefetch_index_k_buffer(9)
        pool.prefetch_kv_buffer(8, used_bound=512)
        pool.prefetch_kv_buffer(8)
        self.assertEqual(transfers, [2])
        key, value = pool.get_kv_buffer(8)
        self.assertEqual(transfers, [2, -2])
        self.assertTrue(key.view(torch.uint8).eq(1).all())
        self.assertEqual(key.data_ptr(), value.data_ptr())
        pool.prefetch_kv_buffer(9)
        self.assertTrue(pool.get_key_buffer(9).view(torch.uint8).eq(3).all())
        self.assertEqual(transfers, [2, -2] * 2)
        pool.prefetch_index_k_buffer(8)
        self.assertIsNone(pool.index_key_cache.get_local_page_views(8))
        self.assertEqual(transfers[-1], -2)
        keys, scales = pool.index_key_cache.get_page_views(8)
        self.assertTrue(keys.view(torch.uint8).eq(7).all())
        self.assertIsNone(scales)
        self.assertEqual(transfers, [2, -2] * 4)
        # Owner participates even when it can serve the view locally.
        pool.prefetch_kv_buffer(10)
        loc = torch.tensor([4])
        layer = SimpleNamespace(layer_id=8)
        rows = torch.ones(1, 1, 576, dtype=torch.bfloat16)
        for lid in (8, 10):
            pool.set_mla_kv_buffer(layer, loc, rows[..., :512], rows[..., 512:], lid)
        self.assertEqual(transfers[-2:], [5, -5])
        self.assertTrue(pool.get_key_buffer(10)[4].eq(1).all())
        self.assertEqual(transfers[-4:], [5, -5] * 2)
        snapshot = pool.get_cpu_copy(loc)
        pool.move_kv_cache(loc + 1, loc)
        self.assertTrue(pool.kv_buffer[2][5].eq(1).all())
        pool.load_cpu_copy(snapshot, loc + 2)
        self.assertTrue(pool.kv_buffer[2][6].eq(1).all())

    def test_dsa_shard_restore_remaps_complete_groups_and_request_row(self):
        pool = self._pool(
            torch.bfloat16,
            pool_cls=LayerSplitNPUDSATokenToKVPoolV2,
            layer_shard_rank=1,
            layer_shard_size=2,
            size=1536,
            page_size=512,
            index_kpool=4,
            index_kpool_compress=True,
            indexer_quant_mode=QUANT_MODE_TOKEN_INT8,
            max_running_requests=3,
            tail_extra_slots=2,
        )
        pool.cpu_offloading_chunk_size = 17
        src = torch.cat((torch.arange(1536, 2048), torch.arange(512, 523)))
        dst = torch.arange(512, 1035)
        main = pool.kv_buffer[2]
        rows = (torch.arange(523) % 127).bfloat16()[:, None, None].expand(-1, 1, 576)
        main[src] = rows
        slots = self._kpool_plan(523, 523).writes.write_loc
        keys = torch.arange(130, dtype=INT8)[:, None].expand(-1, 128)
        scales = torch.arange(1, 131, dtype=torch.float16)
        pool.set_index_k_scale_buffer(10, slots, keys, scales)
        tail = torch.arange(1, 4, dtype=torch.bfloat16)[:, None].expand(-1, 128)
        pool.set_compress_tail_for_request(10, 2, tail, -tail, 3, 520)
        snapshot = pool.get_cpu_copy(src, req_pool_index=2)
        main.zero_()
        pool.index_key_cache.buffer[2].fill_(42)
        for buf in pool.get_compress_tail_buffers(10):
            buf[2].zero_()
        with self.assertRaises(ValueError):
            pool.load_cpu_copy(snapshot, dst[:-1], req_pool_index=1)
        with self.assertRaises(IndexError):
            pool.load_cpu_copy(snapshot, -dst, req_pool_index=1)
        self.assertFalse(main.any())
        pool.load_cpu_copy(snapshot, dst, req_pool_index=torch.tensor([1]))
        self.assertTrue(torch.equal(main[dst], rows))
        k, s = pool.index_key_cache.get_local_page_views(10)
        p, u = dst[3::4] // 512, (dst[3::4] // 4) % 128
        self.assertTrue(torch.equal(k[p, u, 0], keys))
        self.assertTrue(torch.equal(s[p, u, 0], scales))
        # The incomplete group and earlier pages may belong to another request.
        self.assertTrue(k[2, 2:].eq(42).all())
        self.assertTrue(s[2, 2:].view(torch.uint8).eq(42).all())
        self.assertTrue(pool.index_key_cache.buffer[2][0].eq(42).all())
        for buf, expected in zip(pool.get_compress_tail_buffers(10), (tail, -tail)):
            self.assertTrue(torch.equal(buf[1, [4, 5, 0]], expected))
            self.assertFalse(buf[2].any())

    def test_shard_allocation_uses_only_owned_layers(self):
        pool = self._pool(
            torch.bfloat16,
            pool_cls=LayerSplitNPUDSATokenToKVPoolV2,
            layer_shard_rank=1,
            layer_shard_size=2,
        )
        self.assertEqual([b.shape[0] for b in pool.kv_buffer], [0, 0, 512])
        self.assertEqual([b.shape[0] for b in pool.index_key_cache.buffer], [0, 0, 4])
        self.assertEqual(pool.kv_buffer[2].dtype, torch.bfloat16)
        expected_bytes = 2 * (589824 + 4 * 32768)
        self.assertEqual(pool.mem_usage * 2**30, expected_bytes)
        self.assertEqual(pool.get_kv_size_bytes(), expected_bytes)

    def test_dcp_draft_keeps_global_rows_for_every_layer(self):
        parallel = SimpleNamespace(attn_dcp_size=2, dcp_enabled=True)
        with (
            patch.object(memory_pool_npu, "get_parallel", return_value=parallel),
            patch(
                "sglang.srt.mem_cache.memory_pool.get_parallel", return_value=parallel
            ),
        ):
            for skip, expected in (
                (None, [1024] * 3),
                ([False, True, False], [1024, 0, 1024]),
            ):
                with self.subTest(skip_kv_layers=skip):
                    draft = self._pool(
                        torch.bfloat16,
                        pool_cls=NPUDSATokenToKVPoolV2,
                        size=768,
                        page_size=256,
                        dcp_replicated=True,
                        skip_kv_layers=skip,
                    )
                    self.assertFalse(draft.rows_are_dcp_collapsed)
                    self.assertEqual(
                        [buf.shape[0] for buf in draft.kv_buffer], expected
                    )

    def test_shard_allocates_all_owned_main_rows(self):
        target = self._pool(
            torch.bfloat16,
            pool_cls=LayerSplitNPUDSATokenToKVPoolV2,
            layer_shard_rank=0,
            layer_shard_size=2,
        )
        self.assertEqual([buf.shape[0] for buf in target.kv_buffer], [512, 512, 0])
        ptrs, lengths, page_bytes = target.get_contiguous_buf_infos()
        self.assertEqual(ptrs, [buf.data_ptr() for buf in target.kv_buffer[:2]])
        self.assertEqual(target.data_ptrs.tolist(), ptrs + [0])
        self.assertEqual(lengths, [512 * 576 * 2] * 2)
        self.assertEqual(page_bytes, [128 * 576 * 2] * 2)
        self.assertEqual(target.get_kv_layer_ids(), [8, 9])

    def test_empty_stage_and_rank_without_owned_layers(self):
        for count in (0, 3):
            with self.subTest(count=count):
                pool = self._pool(
                    torch.bfloat16,
                    pool_cls=LayerSplitNPUDSATokenToKVPoolV2,
                    layer_num=count,
                    layer_shard_rank=3,
                    layer_shard_size=4,
                )
                # A rank without any owned layers still receives both kinds.
                self.assertEqual(pool.get_kv_size_bytes(), 720896 if count else 0)
                self.assertEqual(pool.data_ptrs.tolist(), [0] * count)
                self.assertEqual(pool.get_contiguous_buf_infos(), ([], [], []))
                (info,) = pool.get_device_pool_infos()
                self.assertEqual(info.layer_ids, ())
                self.assertEqual(info.buffer_info.buffers, ())
                self.assertEqual(info.buffer_info.data_ptrs.numel(), 0)

    def test_c8_main_rows_use_default_allocator(self):
        for dtype, arch35 in ((FP8, True), (INT8, False)):
            cap = resolve_kv_capability(
                kv_cache_dtype=dtype, is_arch35=arch35, soc_name="test"
            )
            with (
                self.subTest(dtype=dtype),
                envs.SGLANG_MOONCAKE_CUSTOM_MEM_POOL.override(None),
                patch.object(torch.cuda, "use_mem_pool") as cuda_pool,
            ):
                pool = self._pool(
                    dtype,
                    pool_cls=NPUDSATokenToKVPoolV2,
                    kv_capability=cap,
                    modelslim_cache_layout=(
                        SimpleNamespace(bytes_per_token=640) if dtype == FP8 else None
                    ),
                )
                self.assertFalse(pool.enable_custom_mem_pool)
                self.assertIsNone(pool.custom_mem_pool)
                cuda_pool.assert_not_called()
                index_page_bytes = 16896 if dtype == FP8 else 16640
                self.assertEqual(
                    pool.get_kv_size_bytes(), 3 * (512 * 656 + 4 * index_page_bytes)
                )
                for buf, ptr in zip(pool.kv_buffer, pool.data_ptrs.tolist()):
                    self.assertEqual(buf.shape, (512, 1, 656))
                    self.assertEqual(buf.dtype, dtype)
                    self.assertTrue(buf.is_contiguous())
                    self.assertEqual(ptr, buf.data_ptr())
                key, value = pool.get_kv_buffer(8)
                self.assertIs(key, pool.kv_buffer[0])
                self.assertIs(pool.get_key_buffer(8), key)
                self.assertEqual(value.shape, (512, 1, 512))
                self.assertEqual(value.dtype, dtype)

    def test_dense_mla_rejects_sparse_offload(self):
        with self.assertRaisesRegex(ValueError, "requires a DSA index cache"):
            self._pool(torch.bfloat16, enable_sparsity_driven_kv_offload=True)

    def test_layer_shard_rejects_offload_before_allocation(self):
        with self.assertRaisesRegex(ValueError, "incompatible with sparse KV offload"):
            self._pool(
                torch.bfloat16,
                pool_cls=LayerSplitNPUDSATokenToKVPoolV2,
                layer_shard_rank=0,
                layer_shard_size=2,
                enable_sparsity_driven_kv_offload=True,
            )

    def test_packed_int8_rejects_sparse_offload(self):
        with self.assertRaisesRegex(ValueError, "unpacked DSA main KV"):
            self._pool(
                INT8,
                pool_cls=NPUDSATokenToKVPoolV2,
                kv_capability=resolve_kv_capability(
                    kv_cache_dtype=INT8, is_arch35=False, soc_name="test"
                ),
                enable_sparsity_driven_kv_offload=True,
            )

    def test_offload_owns_main_rows_and_pointer_table(self):
        with patch.object(
            memory_pool_npu.MLATokenToKVPool, "_allocate_main_kv"
        ) as allocate:
            pool = self._pool(
                torch.bfloat16,
                pool_cls=NPUDSATokenToKVPoolV2,
                enable_sparsity_driven_kv_offload=True,
            )
            allocate.assert_not_called()
        self.assertEqual(pool.kv_buffer, [])
        self.assertIsNone(pool.data_ptrs)
        self.assertEqual(pool.get_kv_size_bytes(), 3 * 4 * 32768)
        self.assertEqual(pool.get_contiguous_buf_infos(), ([], [], []))


class TestNpuMlaPoolLayout(CustomTestCase):
    def test_c8_width_includes_scales_with_or_without_rope(self):
        for dtype, arch35 in ((FP8, True), (INT8, False)):
            for rope_dim, width in ((64, 656), (0, 528)):
                with self.subTest(dtype=dtype, rope_dim=rope_dim):
                    pool = _build_pool(
                        dtype,
                        arch35=arch35,
                        qk_rope_head_dim=rope_dim,
                        kv_cache_dim=None,
                    )
                    self.assertEqual(pool.k_buffer[0, 0, 0].nbytes, width)
        with self.assertRaisesRegex(ValueError, "kv_cache_dim=656"):
            _build_pool(INT8, arch35=False, kv_cache_dim=576)

    def assertLayerIdsAlign(self, pool, expected, expected_state):
        ptrs, _, item_lens = pool.get_contiguous_buf_infos()
        layer_ids = pool.get_kv_layer_ids()
        self.assertEqual(layer_ids, expected)
        self.assertEqual(len(layer_ids), len(ptrs))
        self.assertEqual(len(layer_ids), len(item_lens))
        state_ptrs, _, state_item_lens = pool.get_state_buf_infos()
        state_layer_ids = pool.get_state_layer_ids()
        self.assertEqual(state_layer_ids, expected_state)
        self.assertEqual(len(state_layer_ids), len(state_ptrs))
        self.assertEqual(len(state_layer_ids), len(state_item_lens))
        self.assertTrue(set(ptrs).isdisjoint(state_ptrs))

    def test_packed_pool_layer_ids_match_the_pd_entries(self):
        """Packed KV has no V entries; indexer keys/scales register as state."""
        pool = _build_pool(FP8)
        self.assertEqual(pool.v_buffer.shape[-1], 0)
        self.assertLayerIdsAlign(pool, [0, 1], [0, 1] * 2)

    def test_int8_pool_transfers_packed_k_and_int8_index_k(self):
        """INT8 main KV defaults to INT8 index K and FP16 index scales."""
        pool = _build_pool(INT8, arch35=False)
        self.assertEqual(pool.k_buffer.dtype, INT8)
        self.assertEqual(pool.v_buffer.shape[-1], 0)
        self.assertEqual(pool.index_k_buffer.dtype, INT8)
        self.assertEqual(pool.index_k_scale_buffer.dtype, torch.float16)
        self.assertLayerIdsAlign(pool, [0, 1], [0, 1] * 2)
        _, _, item_lens = pool.get_contiguous_buf_infos()
        page_size = pool.page_size
        self.assertEqual(
            item_lens,
            [PACKED_KV_CACHE_DIM * page_size] * 2,
        )
        self.assertEqual(
            pool.get_state_buf_infos()[2],
            [INDEX_HEAD_DIM * page_size] * 2 + [2 * page_size] * 2,
        )

    def test_int8_main_kv_composes_with_the_int8_indexer(self):
        """The INT8 indexer recipe stacks on the packed INT8 record: PD moves
        K (656 B rows), INT8 index K (128 B rows) and FP16 scales (2 B rows)."""
        pool = _build_pool(INT8, arch35=False, indexer_quant_mode=QUANT_MODE_TOKEN_INT8)
        self.assertTrue(pool.dsa_kv_cache_store_c8)
        self.assertEqual(pool.k_buffer.dtype, INT8)
        self.assertEqual(pool.index_k_buffer.dtype, INT8)
        self.assertEqual(pool.index_k_scale_buffer.dtype, torch.float16)
        self.assertLayerIdsAlign(pool, [0, 1], [0, 1] * 2)
        _, _, item_lens = pool.get_contiguous_buf_infos()
        page_size = pool.page_size
        self.assertEqual(
            item_lens,
            [PACKED_KV_CACHE_DIM * page_size] * 2,
        )
        self.assertEqual(
            pool.get_state_buf_infos()[2],
            [INDEX_HEAD_DIM * page_size] * 2 + [2 * page_size] * 2,
        )

    def test_fp8_record_keeps_its_own_quantized_indexer(self):
        """The arch35 FP8 record already quantizes the indexer (FP8 + FP32
        scale); the INT8 recipe does not stack on it."""
        pool = _build_pool(FP8, indexer_quant_mode=QUANT_MODE_TOKEN_INT8)
        self.assertFalse(pool.indexer_kv_store_int8)
        self.assertEqual(pool.index_k_buffer.dtype, FP8)
        self.assertEqual(pool.index_k_scale_buffer.dtype, torch.float32)

    def test_layer_ids_follow_each_entry_group(self):
        """Index K entries carry indexer_layer_ids (compact layout), unpacked
        pools keep their V entries, and a combined buffer has one per layer."""
        cases = (
            (FP8, {"indexer_layer_ids": (5,)}, [4, 5], [5, 5]),
            (torch.bfloat16, {"indexer_layer_ids": (5,)}, [4, 5, 4, 5], [5]),
            (
                torch.bfloat16,
                {"index_head_dim": None, "use_combined_kv_buffer": True},
                [4, 5],
                [],
            ),
        )
        for dtype, kwargs, expected, expected_state in cases:
            with self.subTest(dtype=dtype, kwargs=kwargs):
                pool = _build_pool(dtype, start_layer=4, **kwargs)
                self.assertLayerIdsAlign(pool, expected, expected_state)

    def test_combined_packed_buffer_gives_a_bf16_rope_placeholder(self):
        """A combined buffer holds only the packed record. As in the split
        layout, the rope cache handed to MLAProlog is an empty BF16 tensor,
        not a zero-width view of the one-byte record."""
        for dtype, arch35 in ((INT8, False), (FP8, True)):
            with self.subTest(dtype=dtype):
                pool = _build_pool(dtype, arch35=arch35, use_combined_kv_buffer=True)
                # Shared readers query the C8 flag under its FP8-era name.
                self.assertTrue(pool.dsa_kv_cache_store_c8)
                self.assertTrue(pool.dsa_kv_cache_store_fp8)
                self.assertEqual(pool.kv_buffer.shape[-1], PACKED_KV_CACHE_DIM)
                k_cache, v_cache = pool.get_kv_buffer(0)
                self.assertEqual(k_cache.dtype, dtype)
                self.assertEqual(v_cache.dtype, torch.bfloat16)
                self.assertEqual(v_cache.shape, (*k_cache.shape[:-1], 0))
                # PD still moves only the combined record, one entry per layer.
                self.assertLayerIdsAlign(pool, [0, 1], [0, 1] * 2)

    def test_combined_unpacked_buffer_keeps_its_rope_slice(self):
        """Without the packed record, the combined buffer's rope cache stays
        a slice of the shared allocation."""
        pool = _build_pool(torch.bfloat16, use_combined_kv_buffer=True)
        self.assertEqual(pool.k_buffer.shape[-1], KV_LORA_RANK)
        self.assertEqual(pool.v_buffer.shape[-1], QK_ROPE_HEAD_DIM)
        self.assertEqual(
            pool.v_buffer.data_ptr(), pool.kv_buffer[..., KV_LORA_RANK:].data_ptr()
        )

    def test_index_k_reads_and_writes_in_the_indexer_dtype(self):
        """The indexer K cache is read and written in its own dtype; only an
        indexer kept in the main KV's byte store (FP8 E5M2 as uint8) is viewed
        back to the KV dtype."""
        bf16, e5m2 = torch.bfloat16, torch.float8_e5m2
        cases = (
            # (kv dtype, arch35, indexer recipe, read dtype, stored dtype)
            (bf16, False, None, bf16, bf16),
            (bf16, False, QUANT_MODE_TOKEN_INT8, INT8, INT8),
            (INT8, False, None, INT8, INT8),
            (INT8, False, QUANT_MODE_TOKEN_INT8, INT8, INT8),
            (FP8, True, None, FP8, FP8),
            (e5m2, False, None, e5m2, torch.uint8),
            (e5m2, False, QUANT_MODE_TOKEN_INT8, INT8, INT8),
        )
        for dtype, arch35, recipe, read_dtype, stored_dtype in cases:
            with self.subTest(dtype=dtype, recipe=recipe):
                pool = _build_pool(dtype, arch35=arch35, indexer_quant_mode=recipe)
                self.assertEqual(pool.index_k_buffer.dtype, stored_dtype)
                self.assertEqual(pool.get_index_k_buffer(0).dtype, read_dtype)
                torch_npu = MagicMock(name="torch_npu")
                with patch.object(
                    memory_pool_npu,
                    "scatter_nd_update_",
                    torch_npu.npu_scatter_nd_update_,
                    create=True,
                ):
                    pool.set_index_k_buffer(
                        0,
                        torch.tensor([1, 2]),
                        torch.zeros(
                            2,
                            INDEX_HEAD_DIM,
                            dtype=INT8 if read_dtype == INT8 else bf16,
                        ),
                    )
                write = torch_npu.npu_scatter_nd_update_.call_args
                self.assertEqual(write.kwargs["impl"], "auto" if arch35 else "ascendc")
                self.assertEqual(write.args[2].dtype, stored_dtype)

    def test_dsa_pool_rejects_fp8_on_a2(self):
        """A pool built without the configurator's check still refuses the
        unpacked FP8 layout that sparse attention would read as packed."""
        with self.assertRaisesRegex(ValueError, "arch35"):
            _build_pool(FP8, arch35=False)

    def test_fp8_pool_without_an_indexer_is_not_packed(self):
        """Dense MLA and ModelSlim FP8 KV pools on arch35 store K and rope
        separately; only the DSA layout has the packed record."""
        layout = SimpleNamespace(
            layout="mla_fp8", key_dtype=FP8, value_dtype=torch.bfloat16
        )
        for kwargs in ({}, {"modelslim_cache_layout": layout}):
            with self.subTest(kwargs=kwargs):
                pool = _build_pool(FP8, index_head_dim=None, **kwargs)
                self.assertFalse(pool.dsa_kv_cache_store_c8)
                self.assertFalse(pool.dsa_kv_cache_store_fp8)
                self.assertEqual(pool.k_buffer.shape[-1], KV_LORA_RANK)
                self.assertEqual(pool.v_buffer.shape[-1], QK_ROPE_HEAD_DIM)
                self.assertIsNone(pool.index_k_buffer)


class TestHostPoolMirrorsTheDevicePool(CustomTestCase):
    """HiCache, decode KV offload and the retraction backup all mirror the
    device pool through MLATokenToKVPoolHost; each mirror takes its dtype and
    width from the device buffer it copies."""

    def _host(self, pool, layout):
        from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost

        host = MLATokenToKVPoolHost(
            pool._mla_buffer_info(),
            host_to_device_ratio=0,
            host_size=0,
            page_size=pool.page_size,
            layout=layout,
            pin_memory=False,
            device_capacity_tokens=pool.size,
            start_layer=pool.start_layer,
            end_layer=pool.start_layer + pool.layer_num,
            target_layer_num=pool.layer_num,
            host_token_capacity=pool.size,
        )
        self.addCleanup(host.destroy)
        return host

    # This layout test does not depend on the CI worker's RAM allowance.
    @patch(
        "sglang.srt.mem_cache.pool_host.base.available_host_memory_bytes",
        return_value=16 * 1024**3,
    )
    def test_quantized_main_kv_mirrors_the_indexer(self, _memory):
        # (main dtype, arch35, indexer recipe, index K dtype, scale dtype)
        cases = (
            (INT8, False, None, INT8, torch.float16),
            (INT8, False, QUANT_MODE_TOKEN_INT8, INT8, torch.float16),
            (FP8, True, None, FP8, torch.float32),
        )
        for dtype, arch35, recipe, index_dtype, scale_dtype in cases:
            pool = _build_pool(dtype, arch35=arch35, indexer_quant_mode=recipe)
            # NPU MLA host pools always use a kv_split layout.
            for layout in ("layer_first_kv_split", "page_first_kv_split"):
                with self.subTest(dtype=dtype, recipe=recipe, layout=layout):
                    host = self._host(pool, layout)
                    self.assertEqual(host.index_k_buffer.dtype, index_dtype)
                    if scale_dtype is None:
                        self.assertIsNone(host.index_k_scale_buffer)
                    else:
                        self.assertEqual(host.index_k_scale_buffer.dtype, scale_dtype)
                    # The packed record has no V; K rows are the 656-byte record.
                    self.assertEqual(
                        host.kv_buffer.element_size() * host.kv_buffer.shape[-1],
                        PACKED_KV_CACHE_DIM,
                    )
                    index_bytes = INDEX_HEAD_DIM * index_dtype.itemsize + (
                        scale_dtype.itemsize if scale_dtype is not None else 0
                    )
                    host_index_bytes = host.index_k_buffer.numel() * (
                        host.index_k_buffer.element_size()
                    )
                    if host.index_k_scale_buffer is not None:
                        host_index_bytes += host.index_k_scale_buffer.numel() * (
                            host.index_k_scale_buffer.element_size()
                        )
                    self.assertEqual(
                        host_index_bytes,
                        index_bytes * len(pool.indexer_layer_ids) * pool.size,
                    )


class TestAscendMlaPoolBuilder(_NpuPatchedTestCase):
    def _build_kwargs(
        self,
        dtype,
        *,
        is_dsa_model,
        requested="auto",
        resolved=None,
        combined=False,
        is_draft_worker=False,
        dcp_size=1,
        indexer_kv_cache_dtype=None,
        disaggregation_mode="null",
        pp_size=1,
        compact=False,
        index_kpool=1,
        build_pool=False,
        use_v2=False,
    ):
        kvc = SimpleNamespace(
            modelslim_cache_layout=None,
            model_config=SimpleNamespace(
                hf_config=_model_config("GlmMoeDsaForCausalLM").hf_config,
                kv_lora_rank=KV_LORA_RANK,
                qk_rope_head_dim=QK_ROPE_HEAD_DIM,
                index_head_dim=INDEX_HEAD_DIM,
            ),
            layer_info=SimpleNamespace(
                start_layer=0, end_layer=2, num_effective_layers=2
            ),
            is_draft_worker=is_draft_worker,
            use_combined_kv_buffer=combined,
            kv_cache_dtype=dtype,
            kv_cache_dtype_str=resolved,
            server_args=SimpleNamespace(
                kv_cache_dtype=requested, indexer_kv_cache_dtype=indexer_kv_cache_dtype
            ),
            device="cpu",
            use_mla_backend=True,
        )
        kvc.model_config.hf_config.index_kpool = index_kpool
        kernel = SimpleNamespace(
            dsa_prefill_backend="ascend", dsa_decode_backend="ascend"
        )
        disagg = SimpleNamespace(
            disaggregation_mode=disaggregation_mode,
            enable_pd_role_switch=False,
            disaggregation_transfer_backend="ascend",
            disaggregation_decode_host_receive_threshold=1,
        )
        parallel = SimpleNamespace(
            attn_dcp_size=dcp_size,
            pp_size=pp_size,
            attn_cp_size=1,
            dcp_enabled=False,
        )
        with (
            get_context().override_server_args(page_size=4),
            envs.SGLANG_NPU_USE_MLA_KV_POOL_V2.override(use_v2),
            patch.object(kv_cache_configurator, "_is_npu", True),
            patch.object(kv_cache_configurator, "_is_hip", False),
            patch.object(
                kv_cache_configurator, "is_deepseek_dsa", return_value=is_dsa_model
            ),
            patch.object(
                kv_cache_configurator, "_should_elide_dsa_index_k", return_value=compact
            ),
            patch.object(
                kv_cache_configurator,
                "dsa_layer_skips_topk",
                side_effect=lambda config, layer: layer == 1,
            ),
            patch.object(
                kv_cache_configurator,
                "get_exec",
                return_value=SimpleNamespace(
                    kernel=kernel, features=SimpleNamespace(enable_memory_saver=False)
                ),
            ),
            patch.object(
                kv_cache_configurator,
                "get_disagg",
                return_value=disagg,
            ),
            patch.object(
                kv_cache_configurator,
                "get_parallel",
                return_value=parallel,
            ),
            patch.object(sparse_kv_config, "is_npu", return_value=True),
            patch.object(
                sparse_kv_config,
                "attention_backends",
                return_value=("ascend", "ascend"),
            ),
            patch.object(sparse_kv_config, "get_disagg", return_value=disagg),
            patch.object(sparse_kv_config, "get_parallel", return_value=parallel),
            patch.object(
                sparse_kv_config,
                "get_schedule",
                return_value=SimpleNamespace(max_running_requests=4),
            ),
            patch.object(
                sparse_kv_config,
                "get_spec",
                return_value=SimpleNamespace(speculative_algorithm="NONE"),
            ),
            patch.object(memory_pool_npu, "NPUMLATokenToKVPool") as pool_cls,
            patch.object(
                memory_pool_npu,
                "NPUDSATokenToKVPoolV2",
                wraps=NPUDSATokenToKVPoolV2 if build_pool else None,
            ) as v2_cls,
            patch.object(
                memory_pool_npu,
                "NPUMLATokenToKVPoolV2",
                wraps=NPUMLATokenToKVPoolV2 if build_pool else None,
            ) as mla_v2_cls,
        ):
            pool = KVCacheConfigurator._build_ascend_mla_kv_pool(
                kvc,
                max_total_num_tokens=16,
                max_running_requests=4,
                is_dsa_model=is_dsa_model,
            )
        if build_pool:
            return pool
        if v2_cls.called:
            return v2_cls.call_args.kwargs
        if mla_v2_cls.called:
            return mla_v2_cls.call_args.kwargs
        return pool_cls.call_args.kwargs

    def test_c8_v2_skips_only_shared_index_pages(self):
        for dtype in (INT8, FP8):
            self._use_npu(arch35=dtype == FP8)
            with (
                self.subTest(dtype=dtype),
                patch("sglang.srt.mem_cache.memory_pool._is_npu", True),
                memory_pool_npu.get_parallel().override(attn_dcp_size=1),
            ):
                pool = self._build_kwargs(
                    dtype, is_dsa_model=True, compact=True, build_pool=True, use_v2=True
                )
                self.assertIsInstance(pool, NPUDSATokenToKVPoolV2)
                self.assertEqual([buf.shape[0] for buf in pool.kv_buffer], [20, 20])
                pages = pool.index_key_cache.buffer
                self.assertEqual([buf.shape[0] for buf in pages], [5, 0])
                self.assertEqual(pages[0].shape[1], 4 * (130 if dtype == INT8 else 132))

    def test_mla_v2_pool_selection_follows_env(self):
        self._use_npu(arch35=True)
        for options in (
            {},
            dict(disaggregation_mode="prefill"),
            dict(index_kpool=2),
            dict(dcp_size=2),
        ):
            with self.subTest(**options):
                kwargs = self._build_kwargs(
                    FP8, is_dsa_model=True, compact=True, **options
                )
                self.assertEqual(kwargs["indexer_layer_ids"], (0,))
                kwargs = self._build_kwargs(
                    FP8, is_dsa_model=True, compact=True, use_v2=True, **options
                )
                self.assertNotIn("indexer_layer_ids", kwargs)
                self.assertEqual(kwargs["skip_topk_layers"], [False, True])
                if "index_kpool" in options:
                    self.assertEqual(kwargs["index_kpool"], options["index_kpool"])

        kwargs = self._build_kwargs(torch.bfloat16, is_dsa_model=True, use_v2=True)
        self.assertIn("skip_topk_layers", kwargs)
        kwargs = self._build_kwargs(
            torch.bfloat16, is_dsa_model=False, use_v2=True
        )
        self.assertNotIn("indexer_layer_ids", kwargs)
        self.assertNotIn("index_head_dim", kwargs)
        self.assertNotIn("index_size", kwargs)
        self.assertNotIn("kv_cache_dim", kwargs)

    def test_dsa_fp8_on_arch35_builds_the_packed_record(self):
        self._use_npu(arch35=True)
        kwargs = self._build_kwargs(FP8, is_dsa_model=True)
        self.assertEqual(kwargs["kv_cache_dim"], PACKED_KV_CACHE_DIM)
        self.assertTrue(kwargs["kv_capability"].main_kv_packed)

    def test_legacy_sparse_kv_offload_rejects_packed_records(self):
        """Legacy offload reads separate unquantized latent and rope buffers,
        whatever the one-byte dtype of the packed record."""
        for dtype, requested, arch35 in (
            (FP8, "fp8_e4m3", True),
            (INT8, "int8", False),
        ):
            self._use_npu(arch35=arch35)
            with (
                self.subTest(dtype=dtype),
                envs.SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD.override(True),
                envs.SGLANG_NPU_ENABLE_FUSED_LIM_COPYSFA.override(False),
            ):
                with self.assertRaisesRegex(
                    ValueError, "SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD"
                ):
                    self._build_kwargs(dtype, is_dsa_model=True, requested=requested)
                # An unpacked pool keeps the offload.
                self._build_kwargs(torch.bfloat16, is_dsa_model=True)

    def test_fused_offload_builds_the_arch35_fp8_kv_pool(self):
        """The real pool builder admits FP8 KV only after the fused-mode
        predicate validates the model, backend, role and parallel topology."""
        self._use_npu(arch35=True)
        with (
            envs.SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD.override(True),
            envs.SGLANG_NPU_ENABLE_FUSED_LIM_COPYSFA.override(True),
        ):
            kwargs = self._build_kwargs(FP8, is_dsa_model=True, requested="fp8_e4m3")

        self.assertEqual(kwargs["kv_cache_dim"], PACKED_KV_CACHE_DIM)
        self.assertTrue(kwargs["kv_capability"].main_kv_packed)

    def test_fused_prefill_and_draft_roles_keep_the_full_fp8_kv_pool(self):
        """Fused offload is target-only: PD-prefill and draft roles resolve no
        offload mode and retain their full FP8 KV token pool."""
        self._use_npu(arch35=True)
        with (
            envs.SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD.override(True),
            envs.SGLANG_NPU_ENABLE_FUSED_LIM_COPYSFA.override(True),
        ):
            for disaggregation_mode, is_draft_worker in (
                ("prefill", False),
                ("null", True),
            ):
                with self.subTest(
                    disaggregation_mode=disaggregation_mode,
                    is_draft_worker=is_draft_worker,
                ):
                    kwargs = self._build_kwargs(
                        FP8,
                        is_dsa_model=True,
                        requested="fp8_e4m3",
                        disaggregation_mode=disaggregation_mode,
                        is_draft_worker=is_draft_worker,
                    )
                    self.assertEqual(kwargs["kv_cache_dim"], PACKED_KV_CACHE_DIM)

    def test_fused_env_does_not_bypass_pool_eligibility_validation(self):
        self._use_npu(arch35=True)
        with (
            envs.SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD.override(True),
            envs.SGLANG_NPU_ENABLE_FUSED_LIM_COPYSFA.override(True),
            self.assertRaisesRegex(ValueError, "PP=1"),
        ):
            self._build_kwargs(
                FP8,
                is_dsa_model=True,
                requested="fp8_e4m3",
                pp_size=2,
            )

    def test_fused_offload_still_rejects_the_arch22_int8_record(self):
        """Fused sparse offload uses FP8 KV; arch22 INT8 remains a
        valid full pool but is not a supported sparse-offload payload."""
        self._use_npu(arch35=False)
        with (
            envs.SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD.override(True),
            envs.SGLANG_NPU_ENABLE_FUSED_LIM_COPYSFA.override(True),
            self.assertRaisesRegex(ValueError, "arch35 fp8_e4m3 KV"),
        ):
            self._build_kwargs(INT8, is_dsa_model=True, requested="int8")

    def test_dcp_reads_the_fp8_record_but_not_the_int8_one(self):
        """DCP sparse attention reads the packed record through
        kv_quant_sparse_flash_attention, which is wired for fp8_e4m3 on
        arch35 only."""
        self._use_npu(arch35=False)
        with self.assertRaisesRegex(ValueError, "--dcp-size"):
            self._build_kwargs(INT8, is_dsa_model=True, requested="int8", dcp_size=2)
        # A draft worker never runs DCP attention.
        self._build_kwargs(
            INT8, is_dsa_model=True, requested="int8", dcp_size=2, is_draft_worker=True
        )
        self._use_npu(arch35=True)
        kwargs = self._build_kwargs(
            FP8, is_dsa_model=True, requested="fp8_e4m3", dcp_size=2
        )
        self.assertEqual(kwargs["kv_cache_dim"], PACKED_KV_CACHE_DIM)

    def test_int8_record_rejects_the_dsa_cache_layer_split(self):
        """The CP layer-split pool does not support INT8 indexer scales."""
        self._use_npu(arch35=False)
        with (
            patch(
                "sglang.srt.layers.cp.utils.get_glm_dsa_cp_layer_shard_info",
                return_value=(0, 2),
            ),
            self.assertRaisesRegex(ValueError, "--enable-dsa-cache-layer-split"),
        ):
            self._build_kwargs(INT8, is_dsa_model=True, requested="int8")
        # Without the layer split the INT8 record builds.
        kwargs = self._build_kwargs(INT8, is_dsa_model=True, requested="int8")
        self.assertTrue(kwargs["kv_capability"].main_kv_packed)

    def test_int8_main_kv_takes_the_int8_indexer_recipe(self):
        """--indexer-kv-cache-dtype int8 reaches the pool on top of an INT8
        main KV; an FP8 main KV quantizes its indexer itself and rejects it."""
        self._use_npu(arch35=False)
        kwargs = self._build_kwargs(
            INT8, is_dsa_model=True, requested="int8", indexer_kv_cache_dtype="int8"
        )
        self.assertEqual(kwargs["indexer_quant_mode"], QUANT_MODE_TOKEN_INT8)
        self.assertTrue(kwargs["kv_capability"].main_kv_packed)
        with self.assertRaisesRegex(ValueError, "non-FP8 main KV cache"):
            resolve_indexer_quant_mode("int8", FP8)

    def test_packed_record_keeps_the_combined_kv_buffer(self):
        """DSA attention reads the record through forward_sparse from the K
        view of the combined buffer, not through the flash_mla reader."""
        for dtype, requested, arch35 in (
            (FP8, "fp8_e4m3", True),
            (INT8, "int8", False),
        ):
            with self.subTest(dtype=dtype):
                self._use_npu(arch35=arch35)
                kwargs = self._build_kwargs(
                    dtype, is_dsa_model=True, requested=requested, combined=True
                )
                self.assertTrue(kwargs["use_combined_kv_buffer"])
                self.assertEqual(kwargs["kv_cache_dim"], PACKED_KV_CACHE_DIM)

    def test_dsa_fp8_on_a2_is_a_startup_error(self):
        """FP8 KV on a non-arch35 NPU used to start a DSA model with an unpacked
        FP8 pool while sparse attention read it as the packed record."""
        self._use_npu(arch35=False)
        # `auto` with an FP8 checkpoint resolves to fp8_e4m3; the message names
        # the resolved value.
        for requested, resolved in (
            ("fp8_e4m3", None),
            ("mxfp8", "mxfp8"),
            ("auto", "fp8_e4m3"),
        ):
            with self.subTest(requested=requested):
                with self.assertRaises(ValueError) as ctx:
                    self._build_kwargs(
                        FP8, is_dsa_model=True, requested=requested, resolved=resolved
                    )
                message = str(ctx.exception)
                self.assertIn(f"--kv-cache-dtype {resolved or requested}", message)
                self.assertIn(A2_SOC, message)
                self.assertIn("bf16", message)

    def test_dsa_int8_on_a2_builds_the_packed_record(self):
        self._use_npu(arch35=False)
        kwargs = self._build_kwargs(INT8, is_dsa_model=True, requested="int8")
        self.assertEqual(kwargs["kv_cache_dim"], PACKED_KV_CACHE_DIM)
        self.assertTrue(kwargs["kv_capability"].main_kv_packed)

    def test_int8_draft_pool_is_packed(self):
        """The draft inherits --kv-cache-dtype int8 and builds the same packed
        record as the target, as an FP8 draft does on arch35."""
        self._use_npu(arch35=False)
        resolved, dtype = configure_kv_cache_dtype(
            server_args_kv_cache_dtype="int8",
            quant_config=None,
            model_dtype=torch.bfloat16,
            is_draft_worker=True,
            is_dflash=False,
            speculative_draft_attention_backend="ascend",
            model_config=_model_config("GlmMoeDsaForCausalLMNextN"),
        )
        kwargs = self._build_kwargs(
            dtype,
            is_dsa_model=True,
            requested="int8",
            resolved=resolved,
            is_draft_worker=True,
        )
        self.assertEqual(kwargs["dtype"], INT8)
        self.assertTrue(kwargs["kv_capability"].main_kv_packed)
        self.assertEqual(kwargs["kv_cache_dim"], PACKED_KV_CACHE_DIM)

    def test_a_draft_that_cannot_read_the_record_keeps_its_compute_dtype(self):
        """INT8 is the packed DSA record only: a dense draft, a DSA draft on
        another backend or an unknown draft would cast K/V to INT8 without
        scales, so each resolves to its compute dtype. The target is untouched."""

        def resolve(arch, backend, *, is_draft_worker=True, is_dflash=True):
            return configure_kv_cache_dtype(
                server_args_kv_cache_dtype="int8",
                quant_config=None,
                model_dtype=torch.bfloat16,
                is_draft_worker=is_draft_worker,
                is_dflash=is_dflash,
                speculative_draft_attention_backend=backend,
                model_config=None if arch is None else _model_config(arch),
            )

        for arch, backend in (
            ("Qwen3ForCausalLM", "ascend"),
            ("Qwen3ForCausalLM", None),
            ("GlmMoeDsaForCausalLM", "triton"),
            (None, "ascend"),
        ):
            with self.subTest(arch=arch, backend=backend):
                self.assertEqual(resolve(arch, backend), ("auto", torch.bfloat16))
        for backend in ("ascend", None):
            with self.subTest(backend=backend):
                self.assertEqual(
                    resolve("GlmMoeDsaForCausalLM", backend), ("int8", INT8)
                )
        self.assertEqual(
            resolve("Qwen3ForCausalLM", None, is_draft_worker=False, is_dflash=False),
            ("int8", INT8),
        )

    def test_dsa_int8_on_arch35_is_a_startup_error(self):
        """arch35 has no INT8 packed path; it must not fall back to a plain
        one-byte cache."""
        self._use_npu(arch35=True)
        with self.assertRaises(ValueError) as ctx:
            self._build_kwargs(INT8, is_dsa_model=True, requested="int8")
        self.assertIn("--kv-cache-dtype int8", str(ctx.exception))
        self.assertIn("fp8_e4m3", str(ctx.exception))

    def test_non_dsa_fp8_keeps_its_own_layout_on_every_soc(self):
        for arch35 in (True, False):
            with self.subTest(arch35=arch35):
                self._use_npu(arch35=arch35)
                kwargs = self._build_kwargs(
                    FP8, is_dsa_model=False, requested="fp8_e4m3"
                )
                self.assertIsNone(kwargs["kv_cache_dim"])
                self.assertIsNone(kwargs["kv_capability"])
                self.assertIsNone(kwargs["index_head_dim"])


class TestNpuIndexerSizing(_NpuPatchedTestCase):
    NUM_LAYERS = 3

    def _indexer_bytes(self, dtype, indexer_kv_cache_dtype=None):
        configurator = object.__new__(DefaultPoolConfigurator)
        kvc = SimpleNamespace(
            kv_cache_dtype=dtype,
            model_config=SimpleNamespace(hf_config=None),
            server_args=SimpleNamespace(
                enable_hisparse=False, indexer_kv_cache_dtype=indexer_kv_cache_dtype
            ),
            is_draft_worker=False,
        )
        with (
            get_context().override_server_args(enable_hisparse=False),
            patch.object(pool_configurator, "_is_npu", True),
            patch.object(
                pool_configurator, "get_dsa_index_head_dim", return_value=INDEX_HEAD_DIM
            ),
            patch.object(pool_configurator, "get_dsa_index_kpool", return_value=1),
        ):
            return configurator._compute_dsa_indexer_cell_size(
                kvc=kvc, num_layers=self.NUM_LAYERS, allocate_all_layers=True
            )

    @staticmethod
    def _pool_indexer_bytes_per_token(pool):
        per_token = pool.index_k_buffer[0][0].nbytes // pool.index_page_size
        if pool.index_k_scale_buffer is not None:
            per_token += pool.index_k_scale_buffer[0][0].nbytes // pool.index_page_size
        return per_token

    def test_sizer_matches_the_pool(self):
        """The sizer and the pool are written separately; a pool that outgrows
        its budget overruns device memory."""
        # FP8 on arch35: FP8 index K plus one FP32 scale; BF16: no scale;
        # INT8 main KV defaults to INT8 index K plus one FP16 scale.
        for dtype, arch35, indexer_kv_cache_dtype, per_token in (
            (FP8, True, None, 132),
            (torch.bfloat16, False, None, 256),
            (INT8, False, None, 130),
            (torch.bfloat16, False, "int8", 130),
            (INT8, False, "int8", 130),
        ):
            with self.subTest(dtype=dtype, indexer=indexer_kv_cache_dtype):
                self._use_npu(arch35=arch35)
                self.assertEqual(
                    self._indexer_bytes(dtype, indexer_kv_cache_dtype),
                    per_token * self.NUM_LAYERS,
                )
                pool = _build_pool(
                    dtype,
                    arch35=arch35,
                    indexer_quant_mode=resolve_indexer_quant_mode(
                        indexer_kv_cache_dtype, dtype
                    ),
                )
                self.assertEqual(self._pool_indexer_bytes_per_token(pool), per_token)


class TestConfigureInt8KvCacheDtype(CustomTestCase):
    def _configure(self, *, is_draft_worker):
        return configure_kv_cache_dtype(
            server_args_kv_cache_dtype="int8",
            quant_config=None,
            model_dtype=torch.bfloat16,
            is_draft_worker=is_draft_worker,
            is_dflash=False,
            speculative_draft_attention_backend="ascend",
            model_config=_model_config("GlmMoeDsaForCausalLM"),
        )

    def test_a_draft_inherits_the_int8_record(self):
        """The target and its DSA draft both resolve --kv-cache-dtype int8."""
        self.assertEqual(self._configure(is_draft_worker=False), ("int8", INT8))
        self.assertEqual(self._configure(is_draft_worker=True), ("int8", INT8))


def _decode_forward_batch(out_cache_loc):
    mode = SimpleNamespace(
        is_decode=lambda: True,
        is_extend=lambda: False,
        is_draft_extend_v2=lambda: False,
        is_target_verify=lambda: False,
    )
    return SimpleNamespace(
        forward_mode=mode,
        out_cache_loc=out_cache_loc,
        seq_lens=torch.tensor([5, 6], dtype=torch.int32),
        attn_dcp_metadata=None,
    )


class _MockedNpuOpsTestCase(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.torch_npu = MagicMock(name="torch_npu")
        self.torch_npu.npu_dynamic_quant.side_effect = lambda x, dst_type: (
            torch.zeros(x.shape, dtype=dst_type),
            torch.ones(x.shape[0]),
        )
        for module in (memory_pool_npu, dsa_npu_indexer):
            p = patch.object(module, "torch_npu", self.torch_npu, create=True)
            p.start()
            self.addCleanup(p.stop)
        self.enterContext(
            patch.multiple(
                memory_pool_npu,
                scatter_nd_update_=self.torch_npu.npu_scatter_nd_update_,
                dynamic_quant=self.torch_npu.npu_dynamic_quant,
                create=True,
            )
        )
        self.enterContext(
            patch.multiple(
                dsa_npu_indexer,
                dynamic_quant=self.torch_npu.npu_dynamic_quant,
                rotary_mul=self.torch_npu.npu_rotary_mul,
                lightning_indexer=self.torch_npu.npu_lightning_indexer,
                create=True,
            )
        )
        self.pool = _build_pool(INT8, arch35=False)
        self.out_cache_loc = torch.tensor([5, 6])

    def _c8_v2_pool(self, dtype):
        self.torch_npu.npu_scatter_nd_update_.side_effect = _scatter_rows
        self.out_cache_loc = torch.tensor([127, 128])
        with (
            patch("sglang.srt.mem_cache.memory_pool._is_npu", True),
            memory_pool_npu.get_parallel().override(attn_dcp_size=1),
        ):
            return NPUDSATokenToKVPoolV2(
                size=256,
                page_size=128,
                dtype=dtype,
                kv_lora_rank=KV_LORA_RANK,
                qk_rope_head_dim=QK_ROPE_HEAD_DIM,
                layer_num=2,
                index_head_dim=INDEX_HEAD_DIM,
                device="cpu",
                enable_memory_saver=False,
                kv_capability=resolve_kv_capability(
                    kv_cache_dtype=dtype, is_arch35=dtype == FP8, soc_name="test"
                ),
            )


class TestPackedKvWriteAndSparseRead(_MockedNpuOpsTestCase):
    def test_v2_prolog_and_sparse_reader_share_packed_pages(self):
        for dtype in (INT8, FP8):
            with self.subTest(dtype=dtype):
                pool = self._c8_v2_pool(dtype)
                self.enterContext(
                    patch.object(
                        pool,
                        "get_kv_buffer",
                        side_effect=AssertionError("Packed C8 should read only K"),
                    )
                )
                with patch(
                    "sglang.srt.hardware_backend.npu.attention.mla_preprocess."
                    "get_token_to_kv_pool",
                    return_value=pool,
                ):
                    pages, kr, slots = NPUFusedMLAPreprocess.get_kv_cache_and_cache_idx(
                        SimpleNamespace(layer_id=1),
                        _decode_forward_batch(self.out_cache_loc),
                    )
                self.assertEqual(pages.shape, (3, 128, 1, 656))
                self.assertEqual(kr.shape, (3, 128, 1, 0))
                self.assertEqual(kr.dtype, torch.bfloat16)
                self.assertEqual(slots.dtype, torch.int32)
                _, reader, _ = self._decode(pool)
                key = reader.call_args.kwargs["key"]
                self.assertIs(reader.call_args.kwargs["value"], key)
                self.assertEqual(key.data_ptr(), pages.data_ptr())
                self.assertEqual(key.shape, pages.shape)
                for page, offset in ((0, 127), (1, 0)):
                    scales = pages[page, offset, 0, 640:].view(torch.float32)
                    torch.testing.assert_close(scales, torch.ones(4))

    def test_decode_writes_and_reads_the_packed_record(self):
        """Sparse attention reads the record by the pool's packed flag, not the
        FP8 dtype: INT8 on A2 and FP8 on arch35."""
        block_table = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
        for dtype, arch35 in ((INT8, False), (FP8, True)):
            with self.subTest(dtype=dtype):
                self.torch_npu.reset_mock()
                pool = _build_pool(dtype, arch35=arch35)
                _, quant_attn, bf16_attn = self._decode(pool, block_table=block_table)
                bf16_attn.assert_not_called()
                self.assertEqual(
                    self.torch_npu.npu_dynamic_quant.call_args.kwargs["dst_type"],
                    dtype,
                )
                written = self.torch_npu.npu_scatter_nd_update_.call_args.args[2]
                self.assertEqual(written.dtype, pool.store_dtype)
                self.assertEqual(written.shape[-1], PACKED_KV_CACHE_DIM)
                key = quant_attn.call_args.kwargs["key"]
                self.assertEqual(key.dtype, dtype)
                self.assertEqual(key.shape[-1], PACKED_KV_CACHE_DIM)
                self.assertIs(quant_attn.call_args.kwargs["block_table"], block_table)

    def test_prefill_reader_uses_plan_pages_and_native_query_heads(self):
        backend = SimpleNamespace(
            qk_rope_head_dim=QK_ROPE_HEAD_DIM,
            token_to_kv_pool=SimpleNamespace(quant_block_size=64),
            forward_metadata=ForwardMetadata(
                block_tables=torch.tensor([[7], [8]], dtype=torch.int32)
            ),
        )
        plan_table = torch.tensor([[0], [1]], dtype=torch.int32)
        query = torch.ones(2, 4, KV_LORA_RANK, dtype=torch.bfloat16)
        query_rope = torch.full((2, 4, QK_ROPE_HEAD_DIM), 2, dtype=torch.bfloat16)
        packed_kv = torch.empty((2, 128, 1, PACKED_KV_CACHE_DIM), dtype=FP8)
        indices = torch.zeros((2, 1, 8), dtype=torch.int32)
        kernel_output = torch.empty_like(query)
        with patch(
            "sglang.srt.hardware_backend.npu.attention.ascend_backend."
            "kv_quant_sparse_flash_attention_torch_npu",
            return_value=kernel_output,
        ) as quant_attn:
            output = AscendAttnBackend._forward_fp8_sparse(
                backend,
                query,
                query_rope,
                packed_kv,
                indices,
                SimpleNamespace(scaling=0.1),
                torch.tensor([1, 2]),
                torch.tensor([5, 6]),
                block_table=plan_table,
                tile_size=128,
            )

        kwargs = quant_attn.call_args.kwargs
        self.assertIs(kwargs["block_table"], plan_table)
        self.assertIs(kwargs["key"], packed_kv)
        self.assertIs(kwargs["value"], packed_kv)
        self.assertIs(kwargs["sparse_indices"], indices)
        self.assertEqual(kwargs["tile_size"], 128)
        torch.testing.assert_close(
            kwargs["query"], torch.cat((query, query_rope), dim=-1)
        )
        torch.testing.assert_close(
            kwargs["actual_seq_lengths_query"], torch.tensor([1, 2], dtype=torch.int32)
        )
        torch.testing.assert_close(
            kwargs["actual_seq_lengths_kv"], torch.tensor([5, 6], dtype=torch.int32)
        )
        self.assertIs(output, kernel_output)

    def test_the_packed_record_is_read_through_the_hybrid_wrapper(self):
        """HybridLinearKVPool forwards the packed flag and the K buffer but
        has no ``store_dtype``: the reader takes the K tensor as it is handed
        back, for INT8 and for FP8."""
        for dtype, arch35 in ((INT8, False), (FP8, True)):
            with self.subTest(dtype=dtype):
                self.torch_npu.reset_mock()
                full_kv_pool = _build_pool(dtype, arch35=arch35)
                pool = object.__new__(HybridLinearKVPool)
                pool.full_kv_pool = full_kv_pool
                pool.full_attention_layer_id_mapping = {0: 0, 1: 1}
                pool.layer_transfer_counter = None
                pool.start_layer = 0
                pool.use_mla = True
                self.assertFalse(hasattr(pool, "store_dtype"))
                _, quant_attn, bf16_attn = self._decode(pool)
                bf16_attn.assert_not_called()
                key = quant_attn.call_args.kwargs["key"]
                self.assertEqual(key.dtype, dtype)
                self.assertEqual(key.shape[-1], PACKED_KV_CACHE_DIM)
                self.assertIs(quant_attn.call_args.kwargs["value"], key)
                self.assertEqual(
                    key.data_ptr(), full_kv_pool.get_kv_buffer(1)[0].data_ptr()
                )

    def test_write_and_read_derive_from_the_pool_quant_block_size(self):
        """The record-width check, the packer's tile and scale columns and the
        sparse read's tile_size all derive from ``quant_block_size`` (default
        128): a pool with another tile packs and reads a wider record."""
        self.assertEqual(self.pool.quant_block_size, 128)

        class _Tile64Pool(memory_pool_npu.NPUMLATokenToKVPool):
            quant_block_size = 64

        dim64 = KV_LORA_RANK + KV_LORA_RANK // 64 * 4 + QK_ROPE_HEAD_DIM * 2
        capability = resolve_kv_capability(
            kv_cache_dtype=INT8, is_arch35=False, soc_name="x"
        )
        parallel = SimpleNamespace(attn_dcp_size=1, attn_dcp_rank=0)
        with (
            get_context().override_server_args(enable_hierarchical_cache=False),
            patch.object(memory_pool_npu, "get_parallel", return_value=parallel),
        ):
            pool = _Tile64Pool(
                16,
                page_size=4,
                dtype=INT8,
                kv_lora_rank=KV_LORA_RANK,
                qk_rope_head_dim=QK_ROPE_HEAD_DIM,
                layer_num=2,
                device="cpu",
                enable_memory_saver=False,
                index_head_dim=INDEX_HEAD_DIM,
                index_size=16,
                start_layer=0,
                end_layer=2,
                indexer_layer_ids=None,
                kv_cache_dim=dim64,
                kv_capability=capability,
            )
        _, quant_attn, _ = self._decode(pool)
        latent = self.torch_npu.npu_dynamic_quant.call_args.args[0]
        self.assertEqual(latent.shape[-1], 64)
        written = self.torch_npu.npu_scatter_nd_update_.call_args.args[2]
        self.assertEqual(written.shape[-1], dim64)
        self.assertEqual(quant_attn.call_args.kwargs["tile_size"], 64)

    def test_rope0_int8_passes_the_compact_record_to_the_custom_reader(self):
        """A 528-byte row must reach the reader that accepts empty query RoPE."""
        pool = _build_pool(INT8, arch35=False, qk_rope_head_dim=0, kv_cache_dim=528)
        expected = torch.ones(2, 4, KV_LORA_RANK, dtype=torch.bfloat16)
        block_table = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
        with patch(
            "sgl_kernel_npu.operators.attention.kv_quant_sparse_flash_attention",
            return_value=(expected, None, None),
        ) as custom_reader:
            result, _, _ = self._decode(
                pool, qk_rope_head_dim=0, block_table=block_table
            )

        self.assertIs(result, expected)
        written = self.torch_npu.npu_scatter_nd_update_.call_args.args[2]
        self.assertEqual((written.dtype, written.shape[-1]), (INT8, 528))
        kwargs = custom_reader.call_args.kwargs
        self.assertEqual(kwargs["query_rope"].shape, (2, 4, 0))
        key = kwargs["packed_kv"]
        self.assertEqual((key.dtype, key.shape[-1]), (INT8, 528))
        self.assertEqual(key.data_ptr(), pool.get_kv_buffer(1)[0].data_ptr())
        self.assertIs(kwargs["block_table"], block_table)
        self.assertFalse(kwargs["return_softmax_lse"])

    def _decode(self, pool, *, qk_rope_head_dim=QK_ROPE_HEAD_DIM, block_table=None):
        backend = object.__new__(AscendAttnBackend)
        backend.kv_lora_rank = KV_LORA_RANK
        backend.qk_rope_head_dim = qk_rope_head_dim
        backend.token_to_kv_pool = pool
        backend.dsa_dcp_target = False
        backend.speculative_num_draft_tokens = None
        backend.forward_metadata = ForwardMetadata(
            block_tables=(
                torch.zeros(2, 4, dtype=torch.int32)
                if block_table is None
                else block_table
            ),
            actual_seq_lengths_kv=torch.tensor([5, 6], dtype=torch.int32),
        )
        tokens, heads = 2, 4
        layer = SimpleNamespace(
            layer_id=1, tp_k_head_num=1, tp_q_head_num=heads, scaling=0.1
        )
        bf16 = torch.bfloat16
        quant_attn = MagicMock(name="npu_kv_quant_sparse_flash_attention")
        bf16_attn = MagicMock(name="npu_sparse_flash_attention")
        with (
            patch.multiple(
                "sglang.srt.hardware_backend.npu.attention.ascend_backend.torch_npu",
                npu_sparse_flash_attention=bf16_attn,
            ),
            patch(
                "sglang.srt.hardware_backend.npu.attention.ascend_backend.kv_quant_sparse_flash_attention_torch_npu",
                quant_attn,
                create=True,
            ),
            # Decode never takes a token-shard plan.
            patch(
                "sglang.srt.hardware_backend.npu.attention.ascend_backend."
                "get_dsa_token_shard_plan",
                return_value=None,
            ),
        ):
            result = backend.forward_sparse(
                torch.zeros(tokens, heads, KV_LORA_RANK, dtype=bf16),
                torch.zeros(tokens, KV_LORA_RANK, dtype=bf16),
                None,
                layer,
                _decode_forward_batch(self.out_cache_loc),
                save_kv_cache=True,
                q_rope=torch.zeros(tokens, heads, qk_rope_head_dim, dtype=bf16),
                k_rope=torch.zeros(tokens, qk_rope_head_dim, dtype=bf16),
                topk_indices=torch.zeros(tokens, 8, dtype=torch.int32),
            )
        return result, quant_attn, bf16_attn


class _FakeRope:
    is_neox_style = False
    cos_sin_cache = torch.zeros(16, 64)

    def __call__(self, positions, q_pe, k_pe):
        return q_pe, k_pe


class _FakeWeightsProj:
    weight = torch.zeros(1, dtype=torch.bfloat16)

    def __init__(self, tokens, heads):
        self.out = torch.zeros(tokens, heads)

    def __call__(self, x):
        return (self.out,)


class TestInt8MainKvIndexer(_MockedNpuOpsTestCase):
    def _run_indexer(self, pool, *, fused_manager=None):
        tokens, heads = 2, 4
        bf16 = torch.bfloat16
        indexer = SimpleNamespace(
            rotary_emb=_FakeRope(),
            wq_b=lambda q: (torch.zeros(tokens, heads * INDEX_HEAD_DIM, dtype=bf16),),
            wk=lambda x: (torch.zeros(tokens, INDEX_HEAD_DIM, dtype=bf16),),
            k_norm=lambda k: k,
            weights_proj=_FakeWeightsProj(tokens, heads),
            n_heads=heads,
            head_dim=INDEX_HEAD_DIM,
            rope_head_dim=64,
            hidden_size=8,
            index_topk=4,
            num_init_tokens=0,
            num_local_tokens=0,
            dsa_enable_prefill_cp=False,
            alt_stream=None,
        )
        attn_backend = SimpleNamespace(
            forward_metadata=SimpleNamespace(
                seq_lens_cpu_int=None,
                seq_lens=torch.tensor([5, 6], dtype=torch.int32),
                actual_seq_lengths_q=None,
                block_tables=torch.zeros(2, 4, dtype=torch.int32),
                sparse_kv_lim_plan=None,
            ),
            is_draft_worker=False,
            use_decode_indexer_request_shard=fused_manager is not None,
            use_fused_sparse_kv=fused_manager is not None,
            sparse_kv_manager=fused_manager,
        )
        with (
            patch.object(
                dsa_npu_indexer, "get_attn_backend", return_value=attn_backend
            ),
            patch.object(dsa_npu_indexer, "get_token_to_kv_pool", return_value=pool),
            patch.object(
                dsa_npu_indexer,
                "get_parallel",
                return_value=SimpleNamespace(
                    dcp_enabled=False, attn_dcp_size=1, attn_tp_size=4, attn_tp_rank=3
                ),
            ),
        ):
            return DSANPUIndexerMixin.forward_npu(
                indexer,
                x=torch.zeros(tokens, 8, dtype=bf16),
                q_lora=torch.zeros(tokens, 16, dtype=bf16),
                positions=torch.zeros(tokens, dtype=torch.long),
                forward_batch=_decode_forward_batch(self.out_cache_loc),
                layer_id=0,
            )

    def test_fused_lim_keeps_all_requests_on_each_tp_rank(self):
        for dtype, uses_fp8_kv in (
            (torch.bfloat16, False),
            (torch.float8_e4m3fn, True),
        ):
            with self.subTest(dtype=dtype):
                manager = MagicMock()
                manager.budget.uses_fp8_kv = uses_fp8_kv
                manager.start_layer = 0
                pool = _build_pool(dtype, arch35=uses_fp8_kv)
                result = self._run_indexer(pool, fused_manager=manager)
                plan = manager.lim_adapter.select.return_value
                manager.prepare_copy_sfa_plan.assert_called_once_with(plan)
                self.assertIs(result, plan.source_ids)
                args = manager.lim_adapter.select.call_args.kwargs
                self.assertEqual(args["query"].shape[0], 2)
                self.assertEqual(args["block_table"].shape[0], 2)
                self.assertEqual("query_scale" in args, uses_fp8_kv)
                self.assertEqual("key_scale" in args, uses_fp8_kv)

    def test_indexer_writes_and_reads_bf16_without_quantization(self):
        """A BF16 main KV without an indexer recipe uses the BF16 indexer."""
        bf16 = torch.bfloat16
        self._run_indexer(_build_pool(bf16, arch35=False))
        self.torch_npu.npu_quant_lightning_indexer.assert_not_called()
        self.torch_npu.npu_dynamic_quant.assert_not_called()
        written = self.torch_npu.npu_scatter_nd_update_.call_args.args[2]
        self.assertEqual(written.dtype, bf16)
        key = self.torch_npu.npu_lightning_indexer.call_args.kwargs["key"]
        self.assertEqual(key.dtype, bf16)

    def test_v2_indexer_scores_the_same_pages_it_writes_across_a_boundary(self):
        for dtype, scale_dtype in ((INT8, torch.float16), (FP8, torch.float32)):
            with (
                self.subTest(dtype=dtype),
                patch.object(torch.ops, "npu", create=True) as ops,
            ):
                pool = self._c8_v2_pool(dtype)
                raw = pool.index_key_cache.buffer[0]
                raw.fill_(42)
                self._run_indexer(pool)
                args = ops.npu_quant_lightning_indexer.call_args.kwargs
                keys, scales = args["key"], args["key_dequant_scale"]
                self.assertEqual((keys.dtype, scales.dtype), (dtype, scale_dtype))
                self.assertEqual(keys.data_ptr(), raw.data_ptr())
                self.assertEqual(scales.data_ptr(), raw.data_ptr() + 128 * 128)
                self.assertEqual(keys.stride(0), raw.stride(0))
                self.assertEqual(
                    scales.stride(0) * scales.element_size(), raw.stride(0)
                )
                for page, offset in ((0, 127), (1, 0)):
                    self.assertTrue((keys[page, offset].view(torch.uint8) == 0).all())
                    self.assertEqual(scales[page, offset].item(), 1.0)
                self.assertTrue((raw[2] == 42).all())

    def test_int8_indexer_quantizes_on_an_int8_main_kv(self):
        """Default and explicit INT8 indexers write keys and scales."""
        for recipe in (None, QUANT_MODE_TOKEN_INT8):
            with self.subTest(recipe=recipe):
                self.torch_npu.reset_mock()
                pool = _build_pool(INT8, arch35=False, indexer_quant_mode=recipe)
                npu_ops = MagicMock(name="torch.ops.npu")
                with patch.object(torch.ops, "npu", npu_ops, create=True):
                    self._run_indexer(pool)
                self.torch_npu.npu_lightning_indexer.assert_not_called()
                self.assertEqual(
                    self.torch_npu.npu_dynamic_quant.call_args.kwargs["dst_type"], INT8
                )
                written = [
                    call.args[2]
                    for call in self.torch_npu.npu_scatter_nd_update_.call_args_list
                ]
                self.assertEqual(
                    sorted(str(w.dtype) for w in written),
                    sorted([str(INT8), str(torch.float16)]),
                )
                read = npu_ops.npu_quant_lightning_indexer.call_args.kwargs
                self.assertEqual(read["key"].dtype, INT8)
                self.assertEqual(read["key_dequant_scale"].dtype, torch.float16)


if __name__ == "__main__":
    unittest.main()
