# SPDX-License-Identifier: GPL-3.0-only
"""CPU and fake-device precision-contract regressions, not GPU qualification."""
import math
from pathlib import Path
import sys
import unittest
import os
from unittest.mock import patch

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "wheel"))
from alu_attn.numerics import (fp16_logits_allowed, gdn_decode_reason,
    legacy_conv_reason, packed_symmetric_zero, relative_max_error, w4a16_zero_offset)


class NumericalPolicyTests(unittest.TestCase):
    def test_all_host_zero_codes_remain_exact(self):
        for raw in (None, "0", "1"):
            self.assertEqual(w4a16_zero_offset("host", raw), 0)
        offset = w4a16_zero_offset("host")
        for code in range(16):
            self.assertEqual(code + offset, code)
        self.assertNotEqual(((0 - 1) & 15) + 1, 0)

    def test_legacy_offsets_and_invalid_format(self):
        self.assertEqual(w4a16_zero_offset("legacy"), 1)
        self.assertEqual(w4a16_zero_offset("legacy", "0"), 0)
        self.assertEqual(w4a16_zero_offset("legacy", "1"), 1)
        for code in range(16):
            self.assertEqual(code + w4a16_zero_offset("legacy"), code + 1)
        for convention, offset in (("bad", None), ("legacy", "2"), ("legacy", "false")):
            with self.assertRaises(ValueError):
                w4a16_zero_offset(convention, offset)

    def test_symmetric_codes_include_signed_int32(self):
        for offset in (0, 1):
            packed = packed_symmetric_zero(offset)
            value = torch.full((1,), packed, dtype=torch.int32).item()
            for i in range(8):
                self.assertEqual(((value >> (4 * i)) & 15) + offset, 8)

    def test_fp32_logits_do_not_silently_round(self):
        self.assertTrue(fp16_logits_allowed(torch.float16))
        self.assertFalse(fp16_logits_allowed(torch.float32))
        self.assertTrue(fp16_logits_allowed(torch.float32, True))
        self.assertFalse(fp16_logits_allowed(torch.bfloat16, True))
        self.assertFalse(fp16_logits_allowed(None, True))
        ref = torch.tensor([1.0001, 65536.0], dtype=torch.float32)
        rounded = ref.half().float()
        self.assertNotEqual(ref[0].item(), rounded[0].item())
        self.assertTrue(torch.isinf(rounded[1]))

    def test_bf16_normal_range_encodings(self):
        # Exhaust the BF16 bit space on CPU. This checks the numeric
        # boundary constants; GPU tests exercise the actual native guard.
        bits = torch.arange(65536, dtype=torch.int32).to(torch.int16)
        magnitude = bits.bitwise_and(0x7fff)
        admitted = magnitude.eq(0) | (magnitude.ge(0x3880) & magnitude.le(0x477f))
        values = bits.view(torch.bfloat16).float().abs()
        expected = values.eq(0) | (values.ge(2.**-14) & values.le(65504.))
        self.assertTrue(torch.equal(admitted, expected))
        self.assertTrue(admitted[0].item())
        self.assertTrue(admitted[0x8000].item())
        self.assertFalse(admitted[1].item())
        self.assertFalse(admitted[0x8001].item())
        self.assertFalse(admitted[0x7f80].item())
        self.assertFalse(admitted[0x7fc0].item())

    def test_bf16_compatibility_sentinel_declines_even_with_opt_in(self):
        from alu_attn.torch_op import _eligible
        with FakeTensorMode(), patch.dict(os.environ, {
                "ALU_ALLOW_BF16_FP16_ATTENTION": "1", "ALU_FORCE": "1"}):
            q = torch.empty((1,2,17,64), device="cuda:0", dtype=torch.bfloat16)
            self.assertFalse(_eligible(q,q,q,.125))
            h = torch.empty_like(q, dtype=torch.float16)
            self.assertTrue(_eligible(h,h,h,.125))

    def test_bf16_paged_apis_refuse_before_workspace_or_native_load(self):
        from alu_attn.paged import create_decode_workspace, paged_attention
        with FakeTensorMode(), patch.dict(os.environ, {"ALU_ALLOW_BF16_FP16_ATTENTION": "1"}):
            q = torch.empty((1,2,64), device="cuda:0", dtype=torch.bfloat16)
            k = torch.empty((1,16,2,64), device="cuda:0", dtype=q.dtype)
            table = torch.empty((1,1), device="cuda:0", dtype=torch.int32)
            lengths = torch.empty((1,), device="cuda:0", dtype=torch.int32)
            loc = torch.empty((2,), device="cuda:0", dtype=torch.int32)
            with self.assertRaisesRegex(ValueError, "BF16 paged/cache decode"):
                create_decode_workspace(q,k,table)
            with self.assertRaisesRegex(ValueError, "BF16 paged/cache decode"):
                paged_attention(q,k,k,table,lengths,loc)

    def test_gemm_verification_rejects_nan_inf_and_wrong_shapes(self):
        ref = torch.tensor([1., 2.])
        self.assertEqual(relative_max_error(ref, ref), 0.)
        self.assertAlmostEqual(relative_max_error(ref + 0.25, ref), 0.125)
        for value in (float("nan"), float("inf"), -float("inf")):
            self.assertTrue(math.isinf(relative_max_error(torch.tensor([value, 2.]), ref)))
            self.assertTrue(math.isinf(relative_max_error(ref, torch.tensor([value, 2.]))))
        self.assertTrue(math.isinf(relative_max_error(ref[:1], ref)))
        self.assertTrue(math.isinf(relative_max_error(ref, torch.zeros_like(ref))))
        self.assertEqual(relative_max_error(torch.zeros_like(ref), torch.zeros_like(ref)), 0.)

    def gdn_inputs(self, state_dtype=torch.float32, decay_dtype=torch.float16):
        def make(shape, dtype=torch.float16):
            return torch.empty(shape, dtype=dtype, device="cuda:0")
        return [make((2, 512)), make((2, 2)), make((2, 2)),
                make((2,), decay_dtype), make((2,), decay_dtype),
                make((4, 2, 128, 128), state_dtype), make((2,), torch.int32),
                make((2, 1, 2, 128))]

    def test_gdn_v4_accepts_fp32_decay_without_narrowing(self):
        with FakeTensorMode():
            for decay in (torch.float16, torch.float32):
                self.assertIsNone(gdn_decode_reason(*self.gdn_inputs(decay_dtype=decay)))
            args = self.gdn_inputs()
            args[4] = torch.empty((2,), dtype=torch.float32, device="cuda:0")
            self.assertIsNone(gdn_decode_reason(*args))

    def test_gdn_legacy_and_v4_state_dtypes_are_distinct(self):
        with FakeTensorMode():
            self.assertIn("FP16", gdn_decode_reason(*self.gdn_inputs(), legacy=True))
            legacy = self.gdn_inputs(state_dtype=torch.float16)
            self.assertIsNone(gdn_decode_reason(*legacy, legacy=True))
            self.assertIn("FP32", gdn_decode_reason(*legacy))
            self.assertIn("decay", gdn_decode_reason(*self.gdn_inputs(torch.float16, torch.float32), legacy=True))

    def test_gdn_rejects_wrong_index_dtype_and_output(self):
        with FakeTensorMode():
            args = self.gdn_inputs()
            args[6] = torch.empty((2,), dtype=torch.int64, device="cuda:0")
            self.assertIn("int32", gdn_decode_reason(*args))
            args = self.gdn_inputs()
            args[7] = torch.empty((2, 1, 2, 128), dtype=torch.bfloat16, device="cuda:0")
            self.assertIn("FP16", gdn_decode_reason(*args))
            args = self.gdn_inputs()
            args[0] = torch.empty((2, 513), dtype=torch.float16, device="cuda:0")
            self.assertIn("packed head", gdn_decode_reason(*args))

    def test_legacy_conv_precision_guard(self):
        with FakeTensorMode():
            args = self.gdn_inputs(torch.float16)
            cs = torch.empty((4, 512, 3), dtype=torch.float16, device="cuda:0")
            cw = torch.empty((512, 4), dtype=torch.float16, device="cuda:0")
            self.assertIsNone(legacy_conv_reason(args[0], args[5], cs, cw, None))
            self.assertIn("FP16", legacy_conv_reason(args[0], args[5], cs.float(), cw, None))


if __name__ == "__main__":
    unittest.main()
