"""Ascend Triton gather for ordinary layerwise MLA and DSA rows."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.hardware_backend.npu.memory_pool_npu import (
    NPUDSATokenToKVPoolV2,
    NPUMLATokenToKVPoolV2,
)
from sglang.srt.layers.dcp.layout import dcp_local_row
from sglang.srt.mem_cache import memory_pool
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=10, suite="extra-b-test-1-npu-a3")


@unittest.skipUnless(
    hasattr(torch, "npu") and torch.npu.is_available(), "requires an Ascend NPU"
)
class TestNpuMlaGather(CustomTestCase):
    def test_dcp_local_physical_slots(self):
        # Rank 1 owns odd pages in the allocator's slot space.
        owned_slots = torch.tensor(
            [1023, 384, 387, 384], device="npu", dtype=torch.int32
        )
        slots = dcp_local_row(owned_slots, dcp_size=2, interleave_size=128)
        self.assertTrue(slots.is_contiguous())
        layer = SimpleNamespace(layer_id=8)
        for cls, dtype, width, dst_dtype, kwargs in (
            (NPUMLATokenToKVPoolV2, torch.bfloat16, 64, torch.float32, {}),
            (
                NPUDSATokenToKVPoolV2,
                torch.float16,
                0,
                torch.float16,
                {"index_head_dim": 128},
            ),
        ):
            with self.subTest(pool=cls.__name__, width=width):
                pool = cls(
                    size=384,
                    page_size=128,
                    dtype=dtype,
                    kv_lora_rank=512,
                    qk_rope_head_dim=width,
                    layer_num=2,
                    start_layer=8,
                    end_layer=10,
                    device="npu",
                    enable_memory_saver=False,
                    **kwargs,
                )
                rows = torch.randn(512, 1, 512 + width).to(dtype)
                pool.kv_buffer[1].copy_(rows)
                expected = rows[[511, 128, 131, 128]].to(dst_dtype)
                empty, empty_rope = pool.get_mla_kv_buffer(layer, slots[:0], dst_dtype)
                self.assertEqual(empty.shape, (0, 1, 512))
                self.assertEqual(empty.dtype, dst_dtype)
                if width:
                    self.assertEqual(empty_rope.shape, (0, 1, width))
                    self.assertEqual(empty_rope.dtype, dst_dtype)
                else:
                    self.assertIsNone(empty_rope)

                with patch.object(
                    memory_pool,
                    "get_mla_kv_buffer_triton",
                    wraps=memory_pool.get_mla_kv_buffer_triton,
                ) as gather:
                    latent, rope = pool.get_mla_kv_buffer(
                        layer, slots, dst_dtype, layer_id_override=9
                    )
                    gather.assert_called_once()
                self.assertTrue(latent.is_contiguous())
                torch.testing.assert_close(latent.cpu(), expected[..., :512])
                if width:
                    self.assertTrue(rope.is_contiguous())
                    torch.testing.assert_close(rope.cpu(), expected[..., 512:])
                else:
                    self.assertIsNone(rope)


if __name__ == "__main__":
    unittest.main()
