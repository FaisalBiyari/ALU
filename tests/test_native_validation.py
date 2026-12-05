# SPDX-License-Identifier: GPL-3.0-only
"""Host parser tests and opt-in native regression tests.

Run GPU tests against the newly built wheels, not old tracked shared objects.
"""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class NativeHostLimits(unittest.TestCase):
    @unittest.skipUnless(shutil.which("c++"), "host C++ compiler required")
    def test_compiled_limits_and_environment_parser(self):
        source = r'''
#include "csrc/alu_native_limits.hpp"
#include <cassert>
int main() {
    using namespace alu_native;
    assert(positive_dim(1) && !positive_dim(0) && !positive_dim(INT_MAX));
    assert(skinny_split_ok(5120,4) && !skinny_split_ok(24,4));
    assert(!skinny_split_ok(32,3) && !split_ok(32,0) && !split_ok(32,-1));
    assert(split_ok(40,5) && !split_ok(40,6));
    unsetenv("ALU_TEST_INT");
    assert(env_int("ALU_TEST_INT",7,0,512)==7);
    setenv("ALU_TEST_INT","",1);
    assert(env_int("ALU_TEST_INT",7,0,512)==7);
    setenv("ALU_TEST_INT","128",1);
    assert(env_int("ALU_TEST_INT",7,0,512)==128);
    for (const char* v : {"-1","513","128x","abc","999999999999999999999999"}) {
        setenv("ALU_TEST_INT",v,1);
        bool rejected=false;
        try { (void)env_int("ALU_TEST_INT",7,0,512); }
        catch (const std::invalid_argument&) { rejected=true; }
        assert(rejected);
    }
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "test.cpp"
            exe = Path(tmp) / "test"
            src.write_text(source)
            subprocess.run(["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror",
                            "-I", str(ROOT), str(src), "-o", str(exe)], check=True)
            subprocess.run([str(exe)], check=True)


@unittest.skipUnless(os.getenv("ALU_TEST_NATIVE_GPU") == "1",
                     "explicit opt-in to installed development GPU wheels required")
class NativeGpuChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from alu_attn import fusednorm_ext, siluact_ext, skinny, smallm_ext, midsm_ext
        if not torch.version.hip or not torch.cuda.is_available():
            raise RuntimeError("ROCm GPU required for native qualification")
        cls.t = torch
        cls.norm, cls.act, cls.skinny = fusednorm_ext, siluact_ext, skinny
        cls.smallm, cls.midsm = smallm_ext, midsm_ext
        torch.manual_seed(71)

    def fp16(self, *shape):
        return self.t.randn(shape, device="cuda", dtype=self.t.float16) * 0.1

    def test_norm_epsilon_and_layout(self):
        t = self.t
        x, residual, w = self.fp16(3, 128), self.fp16(3, 128), self.fp16(128)
        for eps in (1e-6, 0.1):
            y, r = self.norm.fused_add_rmsnorm(x, residual, w, eps)
            s = x.float() + residual.float()
            ref = (s * t.rsqrt(s.square().mean(-1, keepdim=True) + eps) *
                   (w.float() + 1)).half()
            t.testing.assert_close(y, ref, atol=0.002, rtol=0.005)
            t.testing.assert_close(r, s.half(), atol=0, rtol=0)
        with self.assertRaises(RuntimeError):
            self.norm.fused_add_rmsnorm(x, residual.float(), w, 1e-6)
        with self.assertRaises(RuntimeError):
            self.norm.fused_add_rmsnorm(x, residual, w, float("nan"))
        with self.assertRaises(RuntimeError):
            self.norm.rmsnorm(self.fp16(3, 256)[:, :128], w, 1e-6)

    def test_activation_output_contract(self):
        t = self.t
        x = self.fp16(3, 128)
        y = t.empty((3, 64), device=x.device, dtype=x.dtype)
        self.act.silu_and_mul(x, y)
        ref = (t.nn.functional.silu(x[:, :64].float()) * x[:, 64:].float()).half()
        t.testing.assert_close(y, ref, atol=0.002, rtol=0.005)
        for bad in (y[:, :32], y.cpu(), y.float()):
            with self.assertRaises(RuntimeError):
                self.act.silu_and_mul(x, bad)

    def test_skinny_partial_workgroups_and_invalid_split(self):
        t = self.t
        w, x = self.fp16(11, 256), self.fp16(256)
        for p in (1,2,4):
            y = self.skinny.skinny_mm(w, x, p)
            t.testing.assert_close(y, w.float() @ x.float(), atol=0.003, rtol=0.01)
        with self.assertRaises(RuntimeError):
            self.skinny.skinny_mm(w, x, 3)
        with self.assertRaises(RuntimeError):
            self.skinny.skinny_mm(w, x.cpu(), 1)

    def test_small_and_mid_m_dispatch(self):
        t = self.t
        w = self.fp16(11, 256)
        for module, name, m in ((self.smallm, "smallm_mm", 3),
                                (self.midsm, "midsm_mm", 13)):
            fn = getattr(module, name)
            x = self.fp16(m, 256)
            y = fn(w, x, m, 11, 256, 4)
            t.testing.assert_close(y, (x.float() @ w.float().T).half(),
                                   atol=0.003, rtol=0.01)
            with self.assertRaises(RuntimeError):
                fn(w, x, m, 12, 256, 4)
        with self.assertRaises(RuntimeError):
            self.midsm.midsm_mm(w, self.fp16(2,256), 2, 11, 256, 1)


if __name__ == "__main__":
    unittest.main()
