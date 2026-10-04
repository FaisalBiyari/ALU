"""Portable tests: shared C++ indexing/masking and independent Python oracles.

These tests compile CPU code, NOT HIP code, and do not certify GPU numerics.
Run: python -m unittest discover -s tests -p 'test_*host.py' -v
"""
import ctypes as C
import importlib.util
import itertools
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('alu_concurrency_host', ROOT/'package/alu_attn/concurrency.py')
maths = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = maths
spec.loader.exec_module(maths)


def array(values):
    return (C.c_int * len(values))(*values)


class SharedKernelMath(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = shutil.which('c++') or shutil.which('g++') or shutil.which('clang++')
        if not compiler:
            raise RuntimeError('A C++20 compiler is required; do not treat missing checks as PASS')
        cls.tmp = tempfile.TemporaryDirectory()
        so = Path(cls.tmp.name)/'probe.so'
        subprocess.run([compiler, '-std=c++20', '-shared', '-fPIC', '-O2',
                        '-I'+str(ROOT/'kernels'), str(ROOT/'tests/host_decode_probe.cpp'),
                        '-o', str(so)], check=True)
        cls.lib = C.CDLL(str(so))
        cls.lib.alu_probe.argtypes = [C.POINTER(C.c_int)]*3 + [C.c_int]*8 + [C.POINTER(C.c_int)]
        cls.lib.alu_splits.argtypes = [C.c_longlong, C.c_int, C.c_longlong, C.c_int, C.c_int]
        cls.lib.alu_splits.restype = C.c_int
        cls.lib.alu_scratch.argtypes = [C.c_longlong, C.c_int, C.c_int, C.c_int]
        cls.lib.alu_scratch.restype = C.c_longlong

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def check_batch(self, qlens, ctx, pad, append, causal, left, right, chunk, rectangular=False):
        offsets = [0]
        for n in qlens:
            offsets.append(offsets[-1]+n)
        rows = offsets[-1] + (0 if rectangular else 3)
        output = (C.c_int * (7*rows))()
        self.lib.alu_probe(None if rectangular else array(offsets), array(ctx), array(pad),
                           len(qlens), rows, qlens[0] if rectangular else 1,
                           append, causal, left, right, chunk, output)
        # Independent request-by-request oracle; the actual helper does a binary search.
        expected = []
        for b, qlen in enumerate(qlens):
            total = ctx[b] + (qlen if append else 0)
            for j in range(qlen):
                pos = total - qlen + j
                lo = pad[b]
                hi = total
                if left >= 0:
                    lo = max(lo, pos - left + 1)
                if chunk and pos >= 0:
                    lo = max(lo, (pos//chunk)*chunk)
                    hi = min(hi, (pos//chunk+1)*chunk)
                if causal:
                    hi = min(hi, pos+1)
                if right >= 0:
                    hi = min(hi, pos+right+1)
                expected.extend([b, j, qlen, 1, pos, lo, max(hi, lo)])
        if not rectangular:
            expected.extend([0]*21)
        self.assertEqual(list(output), expected)
        return rows

    def test_ragged_masks_empty_requests_and_graph_padding(self):
        rng = random.Random(917)
        checked = 0
        # Boundary 128 demonstrates no hardcoded 64 indexing cap; not a GPU qualification claim.
        for batch, append, causal, left, right, chunk in itertools.product(
                (1,2,3,4,8,16,32,64,128), (False,True), (False,True),
                (-1,1,17), (-1,0,2), (0,16)):
            qlens = [rng.choice((0,1,2,3,5,17)) for _ in range(batch)]
            ctx = [rng.choice((0,1,3,15,16,17,1023,1024,1025,4097)) for _ in range(batch)]
            pad = [rng.randrange(c+1) for c in ctx]
            checked += self.check_batch(qlens,ctx,pad,append,causal,left,right,chunk)
        print(f'HOST_QUERY_ROWS_CHECKED={checked}', flush=True)

    def test_rectangular_masks_match_packed_masks(self):
        for batch,nq,append in itertools.product((1,2,8,64),(1,2,5),(False,True)):
            self.check_batch([nq]*batch,[1025]*batch,[3]*batch,append,True,17,-1,0,True)

    def test_split_plans_and_scratch_match_native(self):
        cases = 0
        for rows,tp,ctx,cu,forced in itertools.product((0,1,2,3,32,64,128,320,640),
                (1,2,4,8),(1,255,256,257,1024,131072),(0,60,72),(0,1,2,16,512)):
            hq,hk = maths.local_head_geometry(24,4,tp)
            p = maths.plan_decode(rows,hq,hk,256,ctx,cu,forced)
            self.assertEqual(p.num_splits,self.lib.alu_splits(rows,hk,ctx,cu,forced))
            self.assertEqual(p.scratch_elements,self.lib.alu_scratch(rows,hq,256,p.num_splits))
            cases += 1
        print(f'HOST_SCHEDULE_CASES_CHECKED={cases}', flush=True)

    def test_future_speculative_tokens_are_masked(self):
        # The first row must not see the following four speculative rows already in the cache.
        out = (C.c_int * 35)()
        self.lib.alu_probe(array([0,5]),array([105]),None,1,5,1,0,1,-1,-1,0,out)
        self.assertEqual([out[7*i+6] for i in range(5)],[101,102,103,104,105])


class CapacityMath(unittest.TestCase):
    def test_tp1_2_4_8(self):
        self.assertEqual([maths.local_head_geometry(24,4,t) for t in (1,2,4,8)],
                         [(24,4),(12,2),(6,1),(3,1)])

    def test_no_hard_64_cap_and_unsplit_scratch_is_zero(self):
        for rows in (64,128,256,512,1024):
            p=maths.plan_decode(rows,6,1,256,131072,60)
            if rows>=256:
                self.assertEqual((p.num_splits,p.scratch_bytes),(1,0))

    def test_mtp_rows_are_not_request_count(self):
        self.assertEqual(64*(1+1),128)
        self.assertEqual(64*(4+1),320)
        self.assertEqual(maths.plan_decode(320,3,1,256,65536,72).num_splits,1)

    def test_page_boundary_lookahead(self):
        args=dict(attention_layers=10,local_kv_heads=1,head_dim=256)
        base=maths.full_attention_kv_bytes([1024]*64,**args)
        extra=maths.full_attention_kv_bytes([1024]*64,lookahead_tokens=1,**args)
        self.assertEqual(extra,2*base)
        self.assertEqual(base,64*1024*10*1*256*2*2)

    def test_invalid_requests_fail(self):
        for rows in (-1,True,1.5):
            with self.assertRaises(ValueError):
                maths.plan_decode(rows,6,1,256,1024,60)
        for args in ((24,4,3),(24,5,8),(25,4,8)):
            with self.assertRaises(ValueError):
                maths.local_head_geometry(*args)
        with self.assertRaises(ValueError):
            maths.full_attention_kv_bytes([100],attention_layers=1,local_kv_heads=1,
                                          head_dim=256,page_size=1000)


if __name__ == '__main__':
    unittest.main(verbosity=2)
