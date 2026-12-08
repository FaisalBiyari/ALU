# SPDX-License-Identifier: GPL-3.0-only
"""CPU orchestration coverage of the actual preflight main, not GPU qualification."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import call, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import gpu_qualification_preflight as preflight
import lds_host
import rocm_host


class PreflightDispatchTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.engine = self.root / "engine.whl"
        self.addon = self.root / "addon.whl"
        self.host = self.root / "host.whl"
        self.report = self.root / "report.json"
        for path in (self.engine, self.addon, self.host):
            path.write_bytes(path.name.encode())
        self.version = "0.34.0+fixture"
        self.modules = {lds_host.MODULE: {"patched_sha256": "f" * 64}}

    def run_worker(self, options=(), *, host=True, bad_engine=False):
        argv = ["preflight", "--engine", str(self.engine), "--engine-sha256",
                "0" * 64 if bad_engine else preflight.digest(self.engine),
                "--addon", str(self.addon), "--addon-sha256", preflight.digest(self.addon),
                "--expected-gpus", "2", "--report", str(self.report)]
        if host:
            argv += ["--host-wheel", str(self.host), "--host-wheel-sha256",
                     preflight.digest(self.host)]
        argv.extend(options)
        torch = ModuleType("torch")
        torch.__version__ = "fixture"
        torch.version = SimpleNamespace(hip="fixture")
        props = SimpleNamespace(name="fixture", gcnArchName="gfx1030",
                                total_memory=1, multi_processor_count=1,
                                shared_memory_per_block=65536)
        torch.cuda = SimpleNamespace(is_available=lambda: True, device_count=lambda: 2,
                                     get_device_properties=lambda i: props,
                                     can_device_access_peer=lambda i, j: True)
        pkg = ModuleType("alu_attn")
        pkg.__path__ = []
        hardware = ModuleType("alu_attn.hardware")
        hardware.probe_hardware = lambda: SimpleNamespace(
            eligible=True, mode="auto", architectures=("gfx1030", "gfx1030"))
        with ExitStack() as stack:
            stack.enter_context(patch.object(sys, "argv", argv))
            stack.enter_context(patch.dict(os.environ, {"ALU_C16_WORKER": "1"}))
            stack.enter_context(patch.dict(sys.modules, {"torch": torch, "alu_attn": pkg,
                                                         "alu_attn.hardware": hardware}))
            stack.enter_context(patch.object(preflight, "check_target"))
            stack.enter_context(patch.object(preflight.metadata, "version", return_value=self.version))
            self.alu_verify = stack.enter_context(patch.object(preflight, "verify_wheel"))
            self.package_verify = stack.enter_context(patch.object(preflight, "verify_package_bytes",
                                                                    return_value=3))
            self.host_identity = stack.enter_context(patch.object(
                lds_host, "verify_host_wheel_identity", return_value=self.version))
            self.host_verify = stack.enter_context(patch.object(
                rocm_host, "verify_wheel", return_value={"modules": self.modules}))
            self.stock_verify = stack.enter_context(patch.object(
                rocm_host, "verify_stock_preimages", return_value={"variant": "stock-fixture"}))
            self.installed = stack.enter_context(patch.object(
                rocm_host, "verify_installed", return_value={
                    "modules": self.modules, "import_origin_verified": True}))
            stack.enter_context(patch.object(preflight, "native_identity", return_value={"fixture": True}))
            stack.enter_context(patch.object(preflight, "verify_native_archive",
                                             return_value={"fixture": {"sha256": "a" * 64}}))
            self.abi_verify = stack.enter_context(patch.object(
                preflight, "verify_installed_native", return_value={"fixture": True}))
            preflight.main()
        self.assertEqual(self.alu_verify.call_args_list, [
            call(self.engine, preflight.ROOT, "engine"),
            call(self.addon, preflight.ROOT, "addon")])
        self.abi_verify.assert_called_once_with({"fixture": True},
                                               expected_hashes={"fixture": "a" * 64}, tp=2)
        result = json.loads(self.report.read_text())
        self.assertEqual(result["status"], "passed")
        self.assertEqual(len(result["devices"]), 2)
        return result

    def test_no_host_still_verifies_engine_and_addon(self):
        result = self.run_worker(host=False)
        self.assertIsNone(result["verified_host"])
        self.host_identity.assert_not_called()
        self.host_verify.assert_not_called()
        self.stock_verify.assert_not_called()
        self.installed.assert_not_called()
        self.assertEqual(self.package_verify.call_args_list, [
            call(self.engine, "alu_attn"), call(self.addon, "alu_qwen3827")])

    def test_stock_uses_stock_verifier_not_variant_verifier(self):
        result = self.run_worker()
        self.host_identity.assert_called_once_with(self.host)
        self.stock_verify.assert_called_once_with(self.host)
        self.host_verify.assert_not_called()
        self.installed.assert_not_called()
        self.assertEqual(result["verified_host"]["variant"], "stock-fixture")
        self.assertEqual(self.package_verify.call_args_list, [
            call(self.engine, "alu_attn"), call(self.addon, "alu_qwen3827"),
            call(self.host, "vllm")])

    def assert_variant(self, flag, dtype):
        result = self.run_worker((flag,))
        self.host_identity.assert_called_once_with(self.host)
        self.host_verify.assert_called_once_with(self.host, bool(dtype))
        self.stock_verify.assert_not_called()
        self.assertEqual(self.installed.call_args_list, [
            call(bool(dtype), expected_version=self.version),
            call(bool(dtype), expected_version=self.version, imports=True)])
        host = result["verified_host"]
        self.assertEqual(host["lds_dtype"], dtype)
        self.assertTrue(host["import_origin_verified"])
        self.assertEqual(host.get("candidate_sha256"), "f" * 64 if dtype else None)

    def test_guard_uses_distinct_host_verifier(self):
        self.assert_variant("--rocm-host-compat", None)

    def test_lds_fp16_uses_distinct_host_verifier(self):
        self.assert_variant("--lds-fp16", "float16")

    def test_lds_bf16_uses_distinct_host_verifier(self):
        self.assert_variant("--lds-bf16", "bfloat16")

    def test_bad_digest_refuses_before_verification(self):
        with self.assertRaisesRegex(ValueError, "trusted wheel digest mismatch"):
            self.run_worker(bad_engine=True)
        self.alu_verify.assert_not_called()
        self.host_verify.assert_not_called()
        self.abi_verify.assert_not_called()
        self.assertFalse(self.report.exists())

    def test_variant_requires_approved_host(self):
        with self.assertRaisesRegex(ValueError, "select one verified host variant"):
            self.run_worker(("--rocm-host-compat",), host=False)
        self.host_verify.assert_not_called()
        self.abi_verify.assert_not_called()
        self.assertFalse(self.report.exists())

    def test_mixed_variant_rejected(self):
        with self.assertRaisesRegex(ValueError, "select one verified host variant"):
            self.run_worker(("--rocm-host-compat", "--lds-fp16"))
        self.host_verify.assert_not_called()
        self.abi_verify.assert_not_called()
        self.assertFalse(self.report.exists())


if __name__ == "__main__":
    unittest.main()
