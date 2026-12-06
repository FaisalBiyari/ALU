# SPDX-License-Identifier: GPL-3.0-only
"""CPU sanity checks for the independent GPU qualification oracle."""
import sys
from pathlib import Path
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpu_reference import attention, chunk_h, compare, dequantize, gdn_step, pack_nibbles


class ReferenceTests(unittest.TestCase):
    def test_attention_alignment_and_empty_rows(self):
        q = torch.zeros((1, 2, 3, 2), dtype=torch.float64)
        k = torch.zeros((1, 1, 2, 2), dtype=torch.float64)
        v = torch.tensor([[[[2., 4.], [6., 8.]]]], dtype=torch.float64)
        out, lse = attention(q, k, v, scale=1., causal=True)
        expected = torch.tensor([[0., 0.], [2., 4.], [4., 6.]], dtype=torch.float64)
        self.assertTrue(torch.equal(out[0, 0], expected))
        self.assertTrue(torch.equal(out[0, 1], expected))
        self.assertTrue(torch.isneginf(lse[..., 0]).all())
        out, _ = attention(q, k, v, scale=1., causal=True, window=(0, 0))
        self.assertTrue(torch.equal(out[0, 0, 2], v[0, 0, 1]))

    def test_attention_gradient_is_finite(self):
        q = torch.ones((1, 2, 3, 2), dtype=torch.float64, requires_grad=True)
        k = torch.ones((1, 1, 2, 2), dtype=torch.float64, requires_grad=True)
        v = k.detach().clone().requires_grad_()
        out, _ = attention(q, k, v, scale=1., causal=True)
        for grad in torch.autograd.grad(out.sum(), (q, k, v)):
            self.assertTrue(torch.isfinite(grad).all())

    def test_nibble_pack_and_zero_offset(self):
        codes = torch.arange(16).reshape(16, 1)
        packed = pack_nibbles(codes, 0)
        self.assertEqual(int(packed[0, 0]), 0x76543210)
        self.assertEqual(int(packed[1, 0]) & 0xffffffff, 0xfedcba98)
        z = torch.arange(16).reshape(1, 16)
        w = torch.arange(16).reshape(1, 16).expand(32, 16)
        scales = torch.ones((1, 16))
        self.assertTrue((dequantize(w, z, scales, 0) == 0).all())
        self.assertTrue((dequantize(w, z, scales, 1) == -1).all())
        with self.assertRaises(ValueError):
            pack_nibbles(torch.full((8,), 16), 0)

    def test_gdn_padding_and_analytic_update(self):
        state = torch.zeros((3, 1, 1, 1))
        state[0] = 7.
        mixed = torch.tensor([[1., 1., 2.], [1., 1., 99.]])
        gate = torch.zeros((2, 1))
        out, new = gdn_step(mixed, gate, gate, torch.zeros(1), torch.zeros(1),
                            state, torch.tensor([1, 0]), 1.)
        self.assertAlmostEqual(float(out[0, 0, 0, 0]), 1., places=5)
        self.assertEqual(float(out[1, 0, 0, 0]), 0.)
        self.assertEqual(float(new[0, 0, 0, 0]), 7.)
        self.assertEqual(float(state[1, 0, 0, 0]), 0.)

    def test_chunk_h_tail_and_state(self):
        k = torch.ones((1, 65, 1, 1))
        w = torch.zeros_like(k)
        u = torch.ones_like(k)
        g = torch.zeros((1, 65, 1))
        h, v, final = chunk_h(k, w, u, g, torch.ones((1, 1, 1, 1)))
        self.assertEqual(h.flatten().tolist(), [1., 65.])
        self.assertTrue((v == 1).all())
        self.assertEqual(float(final.item()), 66.)

    def test_comparison_fails_closed(self):
        actual = torch.tensor([0., 1.], dtype=torch.float32)
        self.assertTrue(compare(actual, actual.double(), atol=0., rtol=0.,
                                dtype=torch.float32)["passed"])
        self.assertFalse(compare(actual, actual.double(), atol=0., rtol=0.,
                                 dtype=torch.float16)["passed"])
        self.assertFalse(compare(actual, actual + 1., atol=0., rtol=0.)["passed"])
        nan = torch.tensor([0., float("nan")])
        record = compare(nan, nan, atol=1., rtol=1.)
        self.assertFalse(record["passed"])
        self.assertEqual(record["actual_nonfinite"], 1)
        with self.assertRaises(ValueError):
            compare(actual, actual[:1], atol=0., rtol=0.)


if __name__ == "__main__":
    unittest.main()
