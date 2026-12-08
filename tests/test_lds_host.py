# SPDX-License-Identifier: GPL-3.0-only
"""CPU policy tests. No Triton compiler or GPU execution is implied."""
import ast
import base64
from contextlib import contextmanager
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
import lds_host as m

# Synthetic launch/reducer fixture only; not a copy of upstream code.
FIXTURE = b'''# Fixture
def unified_attention(
    q, k, v, out, kv_quant_mode=None, use_td=False, output_scale=None
):
    tuned_large_head = (
        head_size == 256
        and current_platform.is_device_capability_family(100)
    )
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


@contextmanager
def fixture_identity(raw):
    # Synthetic tests exercise contracts; the separate pinned-source CI
    # check uses the real constants without any mocked identity.
    with patch.multiple(m, SOURCE_SHA256=m.sha_bytes(raw),
                        SOURCE_BLOB=m.git_blob(raw), SOURCE_SIZE=len(raw)):
        yield


class HostLDSTests(unittest.TestCase):
    def policy(self, *, env=None, hip="6.0", rocm=True, arch="gfx1030:sramecc-",
               lds=65536, invariant=False, dtype="bfloat16"):
        device = NS(type="cuda")
        t = NS(device=device, dtype=dtype)
        probe = Mock(return_value=NS(gcnArchName=arch, shared_memory_per_block=lds))
        ns = dict(torch=NS(version=NS(hip=hip), bfloat16="bfloat16", float16="float16",
                            cuda=NS(get_device_properties=probe)),
                  current_platform=NS(is_rocm=lambda: rocm), KVQuantMode=NS(NONE=0),
                  is_batch_invariant=invariant)
        good = {"ALU_LDS_DTYPE":dtype,"ALU_CI_ISOLATED_RUNNER":"1"}
        with patch.dict(os.environ, good if env is None else env, clear=True):
            exec(compile(m.HELPER, "<policy>", "exec"), ns)
        args = dict(q=t,k=t,v=t,out=t,head_size=128,block_m=16,gqa=4,
                    kv_quant_mode=0,use_td=False,output_scale=None,
                    prefill_tile=32,decode_tile=16)
        return ns["_alu_lds_tiles"], args, probe

    def test_both_tiles_capped_without_mutating_operands(self):
        fn, args, probe = self.policy()
        for head in (128,256,512):
            self.assertEqual(fn(**dict(args,head_size=head)),(16,16,1))
        self.assertEqual(fn(**dict(args,prefill_tile=8,decode_tile=32)),(8,16,1))
        self.assertEqual(args["q"].dtype,"bfloat16")
        self.assertEqual(probe.call_count,4)

    def test_fp16_route_and_precision_mismatch(self):
        fn, args, probe = self.policy(dtype="float16")
        self.assertEqual(fn(**args),(16,16,1))
        self.assertEqual(args["q"].dtype,"float16")
        self.assertIsNone(fn(**dict(args,k=NS(device=args["q"].device,dtype="bfloat16"))))
        fn, args, probe = self.policy(dtype="float16",env={
            "ALU_LDS_DTYPE":"bfloat16","ALU_CI_ISOLATED_RUNNER":"1"})
        self.assertIsNone(fn(**args))
        probe.assert_not_called()

    def test_precision_flags_and_cell_validation(self):
        import argparse
        parser = argparse.ArgumentParser()
        m.add_lds_options(parser)
        self.assertIsNone(parser.parse_args([]).lds_dtype)
        for dtype, flag in m.FLAGS.items():
            self.assertEqual(parser.parse_args([flag]).lds_dtype,dtype)
            self.assertEqual(m.lds_flag(dtype),flag)
        with self.assertRaises(SystemExit):
            parser.parse_args(["--lds-bf16","--lds-fp16"])
        models = {"m":{"int4":False}}
        cell = {"model":"m","profile":"qualification","arms":["compat","active"]}
        m.validate_lds_cells("float16",[cell],models)
        m.validate_lds_cells("bfloat16",[dict(cell,dtype="bfloat16")],models)
        for invalid in (dict(cell,dtype="bfloat16"),dict(cell,profile="tuned"),
                        dict(cell,arms=["compat","active","master-disabled"])):
            with self.assertRaises(ValueError):
                m.validate_lds_cells("float16",[invalid],models)
        with self.assertRaises(ValueError):
            m.validate_lds_cells("float16",[cell],{"m":{"int4":True}})

    def test_startup_opt_in_and_master_and_invariance(self):
        for env in ({},{"ALU_LDS_DTYPE":"bfloat16"},
                    {"ALU_CI_ISOLATED_RUNNER":"1"},
                    {"ALU_LDS_DTYPE":"bfloat16","ALU_CI_ISOLATED_RUNNER":"1",
                     "ALU_DISABLE":"1","ALU_FORCE":"1"}):
            fn,args,probe=self.policy(env=env)
            self.assertIsNone(fn(**args))
            probe.assert_not_called()
        fn,args,probe=self.policy(invariant=True)
        self.assertIsNone(fn(**args))
        probe.assert_not_called()

    def test_invariant_fp16_fixed_tile_is_independent_of_host_tuning(self):
        fn, args, _ = self.policy(invariant=True, dtype="float16")
        for prefill, decode in ((8,32),(64,64),(16,8)):
            self.assertEqual(fn(**dict(args,prefill_tile=prefill,decode_tile=decode)),(16,16,1))
        self.assertIsNone(fn(**dict(args,head_size=256)))
        self.assertIsNone(fn(**dict(args,use_td=True)))
        fn, args, _ = self.policy(invariant=True,dtype="float16",env={
            "ALU_LDS_DTYPE":"float16","ALU_CI_ISOLATED_RUNNER":"1",
            "ALU_DISABLE":"1","ALU_FORCE":"1"})
        self.assertIsNone(fn(**args))

    def test_invariant_cell_and_evidence_are_strictly_scoped(self):
        cell = {"model":"m","profile":"qualification","graphs":False,
                "arms":["compat","active","invariant-compat","invariant-active"],
                "lds_head_sizes":[128]}
        models = {"m":{"int4":False}}
        m.validate_lds_cells("float16",[cell],models)
        for changed in (dict(cell,graphs=True),dict(cell,lds_head_sizes=[256]),
                        dict(cell,arms=["compat","active","invariant-compat"])):
            with self.assertRaises(ValueError):
                m.validate_lds_cells("float16",[changed],models)
        with self.assertRaises(ValueError):
            m.validate_lds_cells("bfloat16",[dict(cell,dtype="bfloat16")],models)
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp)/"worker.log"
            row = "ALU_LDS_ROUTE dtype=float16 rank=0 device=cuda:0 D=128 mode=2d tile=16 stages=1 invariant=1"
            log.write_text(row+"\n")
            self.assertTrue(m.route_evidence(log,"float16",invariant=True)[0]["invariant"])
            with self.assertRaises(ValueError):
                m.route_evidence(log,"float16")
            for invalid in (row.replace("mode=2d","mode=3d"),row.replace("tile=16","tile=8"),
                            row.replace("invariant=1","invariant=0")):
                log.write_text(invalid+"\n")
                with self.assertRaises(ValueError):
                    m.route_evidence(log,"float16",invariant=True)

    def test_hardware_and_precision_boundaries(self):
        for overrides in ({"hip":None},{"rocm":False},{"arch":"gfx90a"},
                          {"arch":"gfx1031"},{"lds":32768},{"lds":None}):
            fn,args,_=self.policy(**overrides)
            self.assertIsNone(fn(**args))
        fn,args,probe=self.policy()
        for changes in ({"head_size":64},{"block_m":32},{"gqa":32},{"gqa":0},
                        {"use_td":True},{"kv_quant_mode":1},{"output_scale":1.},
                        {"k":NS(device=args["q"].device,dtype="float16")},
                        {"out":NS(device=args["q"].device,dtype="float32")},
                        {"v":NS(device=NS(type="cpu"),dtype="bfloat16")}):
            self.assertIsNone(fn(**dict(args,**changes)))
        probe.assert_not_called()

    def test_all_preimage_identifiers_are_required(self):
        with fixture_identity(FIXTURE):
            m.verify_preimage(FIXTURE)
            for changed in ({"SOURCE_SIZE":len(FIXTURE)+1},
                            {"SOURCE_BLOB":"0"*40}, {"SOURCE_SHA256":"0"*64}):
                with patch.multiple(m, **changed), self.assertRaisesRegex(ValueError,"unreviewed"):
                    m.patch_source(FIXTURE)

    def test_pinned_preimage_and_exact_reversible_insert(self):
        with self.assertRaisesRegex(ValueError,"unreviewed"):
            m.patch_source(FIXTURE)
        with fixture_identity(FIXTURE):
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
        with fixture_identity(bad):
            with self.assertRaisesRegex(ValueError,"tile/reducer"):
                m.patch_source(bad)

    def test_wheel_preimage_verification(self):
        with tempfile.TemporaryDirectory() as tmp, fixture_identity(FIXTURE):
            wheel=Path(tmp)/"host.whl"
            raw=m.patch_source(FIXTURE)
            with zipfile.ZipFile(wheel,"w") as z:
                z.writestr(m.MODULE,raw)
            self.assertEqual(m.verify_candidate_wheel(wheel)["candidate_sha256"],m.sha_bytes(raw))
            with zipfile.ZipFile(wheel,"w") as z:
                z.writestr(m.MODULE,FIXTURE)
            with self.assertRaises(ValueError):
                m.verify_candidate_wheel(wheel)

    def test_actual_local_version_label_and_wheel_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            wheel = Path(tmp)/"vllm-0.34.0+g62d4bc3c7.rocm100-cp312-cp312-linux_x86_64.whl"
            with zipfile.ZipFile(wheel,"w") as z:
                z.writestr("vllm-0.34.0+g62d4bc3c7.rocm100.dist-info/METADATA",
                           "Name: vllm\nVersion: 0.34.0+g62d4bc3c7.rocm100\n")
            self.assertEqual(m.verify_host_wheel_identity(wheel),"0.34.0+g62d4bc3c7.rocm100")
            with zipfile.ZipFile(wheel,"w") as z:
                z.writestr("vllm.dist-info/METADATA","Name: vllm\nVersion: 0.34.0\n")
            with self.assertRaisesRegex(ValueError,"identity differ"):
                m.verify_host_wheel_identity(wheel)

    def test_installed_source_record_and_import_origin(self):
        with tempfile.TemporaryDirectory() as tmp, fixture_identity(FIXTURE):
            root = Path(tmp).resolve()
            path = root/m.MODULE
            path.parent.mkdir(parents=True)
            raw = m.patch_source(FIXTURE)
            path.write_bytes(raw)
            record = Mock()
            record.__str__ = Mock(return_value=m.MODULE)
            record.hash = NS(mode="sha256", value=base64.urlsafe_b64encode(
                hashlib.sha256(raw).digest()).decode("ascii").rstrip("="))
            record.size = len(raw)
            dist = NS(version="0.34.0+g62d4bc3c7.rocm100", files=[record],
                      locate_file=lambda name:root/str(name))
            module_name = m.MODULE.removesuffix(".py").replace("/",".")
            fn = NS(__module__=module_name,__code__=NS(co_filename=str(path)))
            module = NS(__file__=str(path),__spec__=NS(origin=str(path)),
                        unified_attention=fn,_alu_lds_tiles=fn)
            host = NS(__file__=str(root/"vllm/__init__.py"),__version__=dist.version)
            with patch.object(m.metadata,"distributions",return_value=[dist]), \
                    patch.object(m.sys,"prefix",str(root)), \
                    patch.object(m,"import_module",side_effect=lambda name:host if name=="vllm" else module):
                self.assertTrue(m.verify_imported_candidate()["import_origin_verified"])
                with self.assertRaisesRegex(ValueError,"approved wheel"):
                    m.verify_installed_candidate(expected_version="0.34.0")
                module.__spec__.origin = "/wrong/module.py"
                with self.assertRaisesRegex(ValueError,"origin"):
                    m.verify_imported_candidate()
                record.size = 0
                with self.assertRaisesRegex(ValueError,"RECORD"):
                    m.verify_installed_candidate()
            with patch.object(m.metadata,"distributions",return_value=[dist,dist]):
                with self.assertRaisesRegex(ValueError,"one installed"):
                    m.verify_installed_candidate()

    def test_policy_evidence_not_silently_absent(self):
        with tempfile.TemporaryDirectory() as tmp:
            log=Path(tmp)/"server.log"
            log.write_text("no route\n")
            with self.assertRaises(ValueError):
                m.route_evidence(log, "bfloat16")
            log.write_text("ALU_LDS_ROUTE dtype=bfloat16 rank=0 device=cuda:0 D=128 mode=2d tile=16 stages=1 invariant=0\n"
                           "ALU_LDS_ROUTE dtype=bfloat16 rank=0 device=cuda:0 D=512 mode=3d tile=16 stages=1 invariant=0\n")
            self.assertEqual(len(m.route_evidence(log, "bfloat16")),2)
            with self.assertRaises(ValueError):
                m.route_evidence(log, "float16")
            log.write_text("ALU_LDS_ROUTE dtype=float16 rank=0 device=cuda:0 D=512 mode=2d tile=16 stages=1 invariant=0\n")
            self.assertEqual(m.route_evidence(log,"float16")[0]["dtype"],"float16")
            log.write_text("ALU_LDS_ROUTE dtype=bfloat16 rank=0 device=cuda:0 D=128 mode=2d tile=32 stages=1 invariant=0\n")
            with self.assertRaises(ValueError):
                m.route_evidence(log, "bfloat16")



    def test_gemma_requires_both_head_sizes_on_every_rank(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "server.log"
            rows = [f"ALU_LDS_ROUTE dtype=float16 rank={rank} device=cuda:0 D={head} mode=2d tile=16 stages=1 invariant=0"
                    for rank in range(4) for head in (256, 512)]
            log.write_text("\n".join(rows) + "\n")
            self.assertEqual(len(m.route_evidence(log, "float16", tp=4, heads=[256, 512])), 8)
            for invalid in (rows[:-1], rows[:-2], rows + [rows[0].replace("rank=0", "rank=4")],
                            rows + [rows[0].replace("stages=1", "stages=2")],
                            [row.replace("rank=0 ", "") for row in rows]):
                log.write_text("\n".join(invalid) + "\n")
                with self.assertRaises(ValueError):
                    m.route_evidence(log, "float16", tp=4, heads=[256, 512])


if __name__ == "__main__":
    unittest.main()
