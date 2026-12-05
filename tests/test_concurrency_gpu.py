# SPDX-License-Identifier: GPL-3.0-only
"""Opt-in GPU regression tests. Require freshly rebuilt development engine."""
import importlib
import os
import unittest
from unittest.mock import patch

@unittest.skipUnless(os.environ.get("ALU_TEST_CONCURRENCY_GPU") == "1",
                     "requires an isolated gfx1030 ROCm GPU and rebuilt engine")
class NativeConcurrencyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch
        if not torch.version.hip or not torch.cuda.is_available():
            raise RuntimeError("ROCm GPU required")
        cls.ext = importlib.import_module("alu_attn.w4a16.alu_w4a16_ext")
        from alu_attn import skinny, _C
        cls.skinny, cls.core = skinny, _C
        if getattr(cls.ext, "W4A16_BUFFER_ABI", 0) != 1:
            raise RuntimeError("rebuild W4A16 extension")
        if getattr(skinny, "SKINNY_TUNING_ABI", 0) != 1:
            raise RuntimeError("rebuild skinny extension")
        if getattr(_C, "GDN_SLOT_VALIDATION_ABI", 0) != 1:
            raise RuntimeError("rebuild GDN extension")

    def packed_inputs(self, m):
        t = self.torch
        k = n = 1024
        x = t.ones((m, k), device="cuda", dtype=t.float16)
        q1 = t.full((k // 8, n), -1717986919, device=x.device, dtype=t.int32)
        q2 = t.full_like(q1, -1431655766)
        z = t.full((k // 32, n // 8), -2004318072, device=x.device, dtype=t.int32)
        scale = t.full((k // 32, n), 0.125, device=x.device, dtype=t.float16)
        return x, q1, q2, z, scale

    def check_outputs(self, a, b):
        t = self.torch
        self.assertNotEqual(a.data_ptr(), b.data_ptr())
        t.testing.assert_close(a, t.full_like(a, 128), atol=0.125, rtol=0.001)
        t.testing.assert_close(b, t.full_like(b, 256), atol=0.25, rtol=0.001)

    def test_w4a16_eager_and_graph_output_independence(self):
        t = self.torch
        with patch.dict(os.environ, {"ALU_W4A16_DEC_THREADS": "256",
                                     "ALU_W4A16_DEC_SPLIT": "256"}):
            x, q1, q2, z, sc = self.packed_inputs(1)
            a = self.ext.gemm(x, q1, z, sc, 0)
            b = self.ext.gemm(x, q2, z, sc, 0)
            self.check_outputs(a, b)
            self.ext.set_capturing(True)
            try:
                t.cuda.synchronize()
                g = t.cuda.CUDAGraph()
                with t.cuda.graph(g):
                    a = self.ext.gemm(x, q1, z, sc, 0)
                    b = self.ext.gemm(x, q2, z, sc, 0)
                for _ in range(3):
                    g.replay()
                    t.cuda.synchronize()
                    self.check_outputs(a, b)
            finally:
                self.ext.set_capturing(False)

    def test_w4a16_prefill_independent_streams(self):
        t = self.torch
        with patch.dict(os.environ, {"ALU_W4A16_PREF_FP16": "1",
                                     "ALU_W4A16_PREF_THREADS": "256",
                                     "ALU_W4A16_PREF_SPLIT": "1"}):
            x, q1, q2, z, sc = self.packed_inputs(512)
            # Warm rocBLAS before starting concurrent work.
            self.ext.gemm(x, q1, z, sc, 0)
            self.ext.gemm(x, q2, z, sc, 0)
            t.cuda.synchronize()
            s1, s2 = t.cuda.Stream(), t.cuda.Stream()
            for _ in range(4):
                with t.cuda.stream(s1):
                    a = self.ext.gemm(x, q1, z, sc, 0)
                with t.cuda.stream(s2):
                    b = self.ext.gemm(x, q2, z, sc, 0)
                t.cuda.synchronize()
                self.check_outputs(a, b)

    def test_independent_graph_pools(self):
        t = self.torch
        x, q1, q2, z, sc = self.packed_inputs(1)
        with patch.dict(os.environ, {"ALU_W4A16_DEC_THREADS": "256",
                                     "ALU_W4A16_DEC_SPLIT": "256"}):
            self.ext.gemm(x, q1, z, sc, 0)
            t.cuda.synchronize()
            g1, g2 = t.cuda.CUDAGraph(), t.cuda.CUDAGraph()
            s1, s2 = t.cuda.Stream(), t.cuda.Stream()
            with t.cuda.graph(g1, stream=s1):
                a = self.ext.gemm(x, q1, z, sc, 0)
            with t.cuda.graph(g2, stream=s2):
                b = self.ext.gemm(x, q2, z, sc, 0)
            for _ in range(3):
                with t.cuda.stream(s1):
                    g1.replay()
                with t.cuda.stream(s2):
                    g2.replay()
                t.cuda.synchronize()
                self.check_outputs(a, b)

    def test_cold_skinny_capture_and_gdn_padding(self):
        t = self.torch
        w = t.ones((44, 256), device="cuda", dtype=t.float16)
        x = t.ones(256, device="cuda", dtype=t.float16)
        idx = t.tensor([1, 0, 0, 2, -1], device="cuda", dtype=t.int32)
        t.cuda.synchronize()
        g = t.cuda.CUDAGraph()
        with t.cuda.graph(g):
            a = self.skinny.skinny_mm16(w, x, -1)
            self.core.gdn_validate_slots(idx, 4)
        g.replay()
        t.cuda.synchronize()
        t.testing.assert_close(a, t.full_like(a, 256), rtol=0, atol=0)

if __name__ == "__main__":
    unittest.main()
