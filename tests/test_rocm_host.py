# SPDX-License-Identifier: GPL-3.0-only
"""CPU fixtures for pinned ROCm host fallback and invariant GEMM policy."""
import ast
from pathlib import Path
import os
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import rocm_host as m
import lds_host as lds


class RocmHostTests(unittest.TestCase):
    def test_warmup_guard_refuses_non_cuda_before_import(self):
        # Extract just the inserted pre-import guard from our policy, not
        # upstream code. Actual upstream bytes are verified separately in CI.
        old, new = m.WARMUP_EDITS[0]
        guard = new.removesuffix(old)
        source = "def warmup():\n" + guard + "    import nonexistent_cuda_only_fixture\n"
        ns = {"current_platform": NS(is_cuda=lambda: False)}
        exec(compile(source, "<guard>", "exec"), ns)
        self.assertIsNone(ns["warmup"]())
        ns["current_platform"] = NS(is_cuda=lambda: True)
        with self.assertRaises(ModuleNotFoundError):
            ns["warmup"]()

    def test_source_roundtrip_rejects_drift(self):
        # Minimal synthetic source, never a replacement for real preimage CI.
        source = b"def f():\n    return 1\n"
        edits = (("    return 1\n","    return 2\n"),)
        identity = {m.WARMUP: (len(source), lds.git_blob(source), lds.sha_bytes(source))}
        with patch.object(m,"IDENTITIES",identity), patch.object(m,"WARMUP_EDITS",edits):
            raw = m.patch(m.WARMUP,source)
            self.assertEqual(m.original(m.WARMUP,raw),source)
            with self.assertRaises(ValueError):
                m.patch(m.WARMUP,source+b"# drift")
            with self.assertRaises(ValueError):
                m.original(m.WARMUP,raw+b"# drift")

    def test_stock_host_requires_original_module_bytes(self):
        import zipfile
        source=b"original\n"
        expected=(len(source),lds.git_blob(source),lds.sha_bytes(source))
        with tempfile.TemporaryDirectory() as tmp:
            wheel=Path(tmp)/"host.whl"
            with patch.object(lds,"verify_host_wheel_identity",return_value="0.34.0"), \
                 patch.object(m,"IDENTITIES",{m.WARMUP:expected}), \
                 patch.object(lds,"SOURCE_SIZE",expected[0]), \
                 patch.object(lds,"SOURCE_BLOB",expected[1]), \
                 patch.object(lds,"SOURCE_SHA256",expected[2]):
                for raw in (source,b"patched\n"):
                    with zipfile.ZipFile(wheel,"w") as archive:
                        archive.writestr(m.WARMUP,raw)
                        archive.writestr(lds.MODULE,source)
                    if raw==source:
                        self.assertEqual(m.verify_stock_preimages(wheel)["variant"],"pinned-stock-preimages")
                    else:
                        with self.assertRaisesRegex(ValueError,"unmodified pinned"):
                            m.verify_stock_preimages(wheel)

    def test_fixed_gemm_scope_and_no_batch_dependent_config(self):
        helper = next(n for n in ast.parse(m.GEMM_HELPER).body if isinstance(n,ast.FunctionDef))
        device = NS(type="cuda")
        tensor = NS(device=device,dtype="float16")
        props = NS(gcnArchName="gfx1030",shared_memory_per_block=65536)
        log = Mock()
        ns = {"_alu_inv_os":os,"_alu_inv_logger":log,"envs":NS(VLLM_BATCH_INVARIANT=True),
              "current_platform":NS(is_rocm=lambda:True),
              "torch":NS(version=NS(hip="test"),float16="float16",
                         cuda=NS(get_device_properties=lambda d:props),
                         distributed=NS(is_initialized=lambda:False))}
        exec(compile(ast.Module(body=[helper],type_ignores=[]),"<gemm>","exec"),ns)
        fn = ns["_alu_invariant_gemm_config"]
        default = {"BLOCK_SIZE_M":128,"BLOCK_SIZE_N":128,"BLOCK_SIZE_K":64,
                   "num_stages":3,"num_warps":8,"GROUP_SIZE_M":8}
        good = {"ALU_LDS_DTYPE":"float16","ALU_CI_ISOLATED_RUNNER":"1"}
        with patch.dict(os.environ,good,clear=True):
            expected = dict(default,BLOCK_SIZE_M=32,BLOCK_SIZE_N=64,BLOCK_SIZE_K=32,
                            num_stages=1,num_warps=4)
            self.assertEqual(fn(tensor,tensor,default,"mm"),expected)
            self.assertEqual(fn(tensor,tensor,default,"bmm"),expected)
            self.assertEqual(default["BLOCK_SIZE_M"],128)
            props.gcnArchName = "gfx90a"
            self.assertIsNone(fn(tensor,tensor,default,"mm"))
            props.gcnArchName = "gfx1030"
            ns["envs"].VLLM_BATCH_INVARIANT = False
            self.assertIsNone(fn(tensor,tensor,default,"mm"))
            ns["envs"].VLLM_BATCH_INVARIANT = True
            self.assertIsNone(fn(tensor,NS(device=device,dtype="bfloat16"),default,"mm"))
        for bad in ({},dict(good,ALU_DISABLE="1",ALU_FORCE="1"),
                    dict(good,ALU_LDS_DTYPE="bfloat16")):
            with patch.dict(os.environ,bad,clear=True):
                self.assertIsNone(fn(tensor,tensor,default,"mm"))

    def test_invariant_gemm_evidence_requires_all_ranks(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp)/"worker.log"
            line = "ALU_INVARIANT_GEMM_LDS rank=0 kind=mm dtype=float16 bm=32 bn=64 bk=32 warps=4 stages=1"
            log.write_text(line+"\n"+line.replace("rank=0","rank=1")+"\n")
            self.assertEqual(len(m.invariant_gemm_evidence(log,2)),2)
            for bad in (line, line.replace("bm=32","bm=64"),
                        line+"\n"+line.replace("rank=0","rank=2")):
                log.write_text(bad+"\n")
                with self.assertRaises(ValueError):
                    m.invariant_gemm_evidence(log,2)


if __name__ == "__main__":
    unittest.main()
