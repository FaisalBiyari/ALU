# SPDX-License-Identifier: GPL-3.0-only
"""CPU policy tests. No Triton compiler or GPU execution is implied."""
import ast
import hashlib
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bf16_lds_host as m

# Synthetic launch/reducer fixture only; not a copy of upstream code.
FIXTURE = b'''# Fixture
def unified_attention(
    q, k, v, out, kv_quant_mode=None, use_td=False, output_scale=None
):
    grid: tuple[Any, ...]
    if not use_3d:
        grid = (1, 1)
        tile_size = TILE_SIZE_PREFILL
    else:
        grid = (1, 1, 2)
        tile_size = TILE_SIZE_DECODE
    kernel_unified_attention[grid](TILE_SIZE=tile_size)
    if use_3d:
        reduce_segments[grid](TILE_SIZE=TILE_SIZE_DECODE)
'''


class HostLDSTests(unittest.TestCase):
    def policy(self, *, env=None, hip="6.0", rocm=True, arch="gfx1030:sramecc-",
               lds=65536, invariant=False):
        device = NS(type="cuda")
        t = NS(device=device, dtype="bf16")
        probe = Mock(return_value=NS(gcnArchName=arch, shared_memory_per_block=lds))
        ns = dict(torch=NS(version=NS(hip=hip), bfloat16="bf16",
                            cuda=NS(get_device_properties=probe)),
                  current_platform=NS(is_rocm=lambda: rocm), KVQuantMode=NS(NONE=0),
                  is_batch_invariant=invariant)
        good = {"ALU_EXPERIMENTAL_BF16_LDS":"1","ALU_CI_ISOLATED_RUNNER":"1"}
        with patch.dict(os.environ, good if env is None else env, clear=True):
            exec(compile(m.HELPER, "<policy>", "exec"), ns)
        args = dict(q=t,k=t,v=t,out=t,head_size=128,block_m=16,gqa=4,
                    kv_quant_mode=0,use_td=False,output_scale=None,
                    prefill_tile=32,decode_tile=16)
        return ns["_alu_bf16_lds_tiles"], args, probe

    def test_both_tiles_capped_without_mutating_operands(self):
        fn, args, probe = self.policy()
        for head in (128,256,512):
            self.assertEqual(fn(**dict(args,head_size=head)),(16,16,1))
        self.assertEqual(fn(**dict(args,prefill_tile=8,decode_tile=32)),(8,16,1))
        self.assertEqual(args["q"].dtype,"bf16")
        self.assertEqual(probe.call_count,4)

    def test_startup_opt_in_and_master_and_invariance(self):
        for env in ({},{"ALU_EXPERIMENTAL_BF16_LDS":"1"},
                    {"ALU_CI_ISOLATED_RUNNER":"1"},
                    {"ALU_EXPERIMENTAL_BF16_LDS":"1","ALU_CI_ISOLATED_RUNNER":"1",
                     "ALU_DISABLE":"1","ALU_FORCE":"1"}):
            fn,args,probe=self.policy(env=env)
            self.assertIsNone(fn(**args))
            probe.assert_not_called()
        fn,args,probe=self.policy(invariant=True)
        self.assertIsNone(fn(**args))
        probe.assert_not_called()

    def test_hardware_and_precision_boundaries(self):
        for overrides in ({"hip":None},{"rocm":False},{"arch":"gfx90a"},
                          {"arch":"gfx1031"},{"lds":32768},{"lds":None}):
            fn,args,_=self.policy(**overrides)
            self.assertIsNone(fn(**args))
        fn,args,probe=self.policy()
        for changes in ({"head_size":64},{"block_m":32},{"gqa":32},{"gqa":0},
                        {"use_td":True},{"kv_quant_mode":1},{"output_scale":1.},
                        {"k":NS(device=args["q"].device,dtype="fp16")},
                        {"out":NS(device=args["q"].device,dtype="fp32")},
                        {"v":NS(device=NS(type="cpu"),dtype="bf16")}):
            self.assertIsNone(fn(**dict(args,**changes)))
        probe.assert_not_called()

    def test_pinned_preimage_and_exact_reversible_insert(self):
        with self.assertRaisesRegex(ValueError,"unreviewed"):
            m.patch_source(FIXTURE)
        with patch.object(m,"SOURCE_SHA256",m.sha_bytes(FIXTURE)):
            raw=m.patch_source(FIXTURE)
            self.assertEqual(m.original_source(raw),FIXTURE)
            self.assertEqual(raw.count(m.HELPER.encode()),1)
            self.assertEqual(raw.count(m.LAUNCH.encode()),1)
            self.assertLess(raw.index(m.LAUNCH.encode()),raw.index(m.GRID.encode()))
            self.assertIn(b"TILE_SIZE=TILE_SIZE_DECODE",raw)
            with self.assertRaises(ValueError):
                m.patch_source(raw)
            with self.assertRaises(ValueError):
                m.original_source(raw+b"# drift")
        bad=FIXTURE.replace(b"TILE_SIZE=TILE_SIZE_DECODE",b"TILE_SIZE=tile_size")
        with patch.object(m,"SOURCE_SHA256",m.sha_bytes(bad)):
            with self.assertRaisesRegex(ValueError,"tile/reducer"):
                m.patch_source(bad)

    def test_wheel_preimage_verification(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(m,"SOURCE_SHA256",m.sha_bytes(FIXTURE)):
            wheel=Path(tmp)/"host.whl"
            raw=m.patch_source(FIXTURE)
            with zipfile.ZipFile(wheel,"w") as z:
                z.writestr(m.MODULE,raw)
            self.assertEqual(m.verify_candidate_wheel(wheel)["candidate_sha256"],m.sha_bytes(raw))
            with zipfile.ZipFile(wheel,"w") as z:
                z.writestr(m.MODULE,FIXTURE)
            with self.assertRaises(ValueError):
                m.verify_candidate_wheel(wheel)

    def test_policy_evidence_not_silently_absent(self):
        with tempfile.TemporaryDirectory() as tmp:
            log=Path(tmp)/"server.log"
            log.write_text("no route\n")
            with self.assertRaises(ValueError):
                m.route_evidence(log)
            log.write_text("ALU_BF16_LDS_CANDIDATE device=cuda:0 D=128 mode=2d tile=16 stages=1\n"
                           "ALU_BF16_LDS_CANDIDATE device=cuda:0 D=512 mode=3d tile=16 stages=1\n")
            self.assertEqual(len(m.route_evidence(log)),2)
            log.write_text("ALU_BF16_LDS_CANDIDATE device=cuda:0 D=128 mode=2d tile=32 stages=1\n")
            with self.assertRaises(ValueError):
                m.route_evidence(log)


if __name__ == "__main__":
    unittest.main()
