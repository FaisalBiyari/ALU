# SPDX-License-Identifier: GPL-3.0-only
"""Environment contract regression tests; no GPU or vLLM required."""
import contextlib
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "wheel"))
sys.path.insert(0, str(ROOT / "addons"))
from alu_attn import hardware, platform
from alu_qwen3827 import policy
from test_hardware_policy import fake_torch


class EnvironmentPolicyTests(unittest.TestCase):
    def setUp(self):
        self.compiler_env = os.environ.copy()
        env = patch.dict(os.environ, {}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        version = patch.object(platform, "_host_vllm_version", return_value="0.34.0")
        version.start()
        self.addCleanup(version.stop)

    def test_boolean_defaults_and_explicit_values(self):
        for default in (False, True):
            self.assertEqual(hardware.env_set("ALU_FIXTURE", default), default)
            for value in ("", "  ", "0", "False", " NO ", "OFF", "\tfalse\n"):
                with self.subTest(value=value, default=default), patch.dict(os.environ, {"ALU_FIXTURE": value}):
                    self.assertFalse(hardware.env_set("ALU_FIXTURE", default))
            for value in ("1", "True", "YES", " on ", "2", "other"):
                with self.subTest(value=value, default=default), patch.dict(os.environ, {"ALU_FIXTURE": value}):
                    self.assertTrue(hardware.env_set("ALU_FIXTURE", default))

    def test_all_components_master_disable_before_probe(self):
        with patch.dict(os.environ, {"ALU_DISABLE": "YES", "ALU_FORCE": "1", "HSA_OVERRIDE_GFX_VERSION": "10.3.0"}), \
             patch.object(hardware, "probe_hardware") as probe:
            for part in hardware.PARTS:
                result = hardware.component_status(part)
                self.assertFalse(result.eligible)
                self.assertEqual(result.reason, "disabled (ALU_DISABLE)")
            probe.assert_not_called()

    def test_component_disable_wins_on_automatic_forced_and_override_targets(self):
        for mode, arch, env in (("auto", "gfx1030", {}), ("forced", "gfx1032", {"ALU_FORCE": "1"}),
                                ("override", "gfx1032", {"HSA_OVERRIDE_GFX_VERSION": "10.3.0"})):
            with patch.dict(os.environ, env), patch.dict(sys.modules, {"torch": fake_torch([arch])}):
                for part in hardware.PARTS:
                    with self.subTest(mode=mode, part=part), patch.dict(os.environ, {f"ALU_DISABLE_{part}": "on", f"ALU_FORCE_{part}": "yes"}):
                        status = hardware.component_status(part)
                        self.assertFalse(status.eligible)
                        self.assertEqual(status.reason, f"disabled (ALU_DISABLE_{part})")
                        other = next(p for p in hardware.PARTS if p != part)
                        self.assertTrue(hardware.component_status(other).eligible)

    def test_batch_invariance_is_host_owned_and_cannot_be_forced(self):
        with patch.dict(os.environ, {"VLLM_BATCH_INVARIANT": "1", "ALU_FORCE": "1",
                                     "HSA_OVERRIDE_GFX_VERSION": "10.3.0"}), \
             patch.dict(sys.modules, {"torch": fake_torch(["gfx1030"])}), \
             patch.object(platform, "_backend_binary_available") as binary, \
             patch.object(platform, "_qr_binary_available") as qr:
            for part in hardware.PARTS:
                with patch.dict(os.environ, {f"ALU_FORCE_{part}": "1"}):
                    self.assertEqual(hardware.disabled_by(part), "VLLM_BATCH_INVARIANT")
                    self.assertFalse(hardware.component_status(part).eligible)
                    self.assertFalse(hardware.part_forced(part))
            base = platform.resolve_capability()
            self.assertTrue(base["_meta"]["platform_eligible"])
            self.assertFalse(any(base[p]["enabled"] for p in platform._BASE_PARTS))
            addon = policy.resolve_addon_capability()
            self.assertFalse(addon["base_on"])
            binary.assert_not_called()
            qr.assert_not_called()
            with patch.dict(os.environ, {"ALU_DISABLE_GEMM": "1"}):
                self.assertEqual(hardware.disabled_by("GEMM"), "ALU_DISABLE_GEMM")
        with patch.dict(os.environ, {"VLLM_BATCH_INVARIANT": "0"}), \
             patch.dict(sys.modules, {"torch": fake_torch(["gfx1030"])}):
            self.assertTrue(hardware.component_status("GEMM").eligible)

    def test_per_part_force_does_not_leak(self):
        with patch.dict(sys.modules, {"torch": fake_torch(["gfx1032"])}):
            for part in hardware.PARTS:
                with self.subTest(part=part), patch.dict(os.environ, {f"ALU_FORCE_{part}": "TRUE"}):
                    snapshot = hardware.probe_hardware()
                    for other in hardware.PARTS:
                        status = hardware.component_status(other, snapshot)
                        self.assertEqual(status.eligible, part == other)
                        self.assertEqual(status.mode, "forced" if part == other else "off")

    def test_reports_name_actual_component_disable(self):
        with patch.dict(sys.modules, {"torch": fake_torch(["gfx1030"])}), \
             patch.dict(os.environ, {"ALU_FORCE": "1", "ALU_DISABLE_BACKEND": "true", "ALU_DISABLE_GEMM": "YES"}), \
             patch.object(platform, "_qr_binary_available", return_value=(True, "fixture.so")), \
             patch.object(platform, "_backend_binary_available", return_value=(True, "ok")) as binary:
            base = platform.resolve_capability()
            addon = policy.resolve_addon_capability()
            self.assertEqual(base["BACKEND"]["reason"], "disabled (ALU_DISABLE_BACKEND)")
            self.assertEqual(addon["GEMM"]["reason"], "disabled (ALU_DISABLE_GEMM)")
            self.assertTrue(addon["GDN_DECODE"]["enabled"])
            self.assertTrue(addon["GDN_PREFILL"]["enabled"])
            self.assertEqual([call.args for call in binary.call_args_list], [("GDN_DECODE",), ("GDN_PREFILL",)])
            with contextlib.redirect_stdout(io.StringIO()) as out:
                policy.report_addon_capability(addon)
            self.assertIn("disabled (ALU_DISABLE_GEMM)", out.getvalue())

    def test_w4a16_alias_precedes_binary_load(self):
        from alu_attn.w4a16 import plugin
        with patch.dict(os.environ, {"ALU_W4A16_DISABLE": " yes ", "ALU_FORCE_W4A16": "1"}), \
             patch.object(hardware, "probe_hardware") as probe, \
             patch.object(plugin.importlib.util, "spec_from_file_location") as loader:
            with contextlib.redirect_stdout(io.StringIO()) as out:
                plugin.register()
            self.assertIn("disabled (ALU_W4A16_DISABLE)", out.getvalue())
            probe.assert_not_called()
            loader.assert_not_called()

    def test_disabled_binary_gate_does_not_probe(self):
        with patch.dict(os.environ, {"ALU_DISABLE_BACKEND": "1", "ALU_DISABLE_QUICK_REDUCE": "1", "ALU_FORCE": "1"}), \
             patch.object(hardware, "probe_hardware") as probe:
            self.assertEqual(platform._backend_binary_available(), (False, "disabled (ALU_DISABLE_BACKEND)"))
            self.assertEqual(platform._qr_binary_available(), (False, "disabled (ALU_DISABLE_QUICK_REDUCE)"))
            probe.assert_not_called()

    @unittest.skipUnless(shutil.which("c++"), "host C++ compiler unavailable")
    def test_native_boolean_parser_matches_python(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "test.cpp"
            binary = Path(temporary) / "test"
            source.write_text('#include "alu_env.hpp"\n#include <iostream>\nint main() { std::cout << alu::env_flag("ALU_FIXTURE") << alu::env_flag("ALU_FIXTURE", true); }\n')
            subprocess.run([shutil.which("c++"), "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I", str(ROOT / "csrc"), str(source), "-o", str(binary)], check=True, capture_output=True, env=self.compiler_env)
            for value in (None, "", "  ", "0", " FALSE ", "No", "OFF", "\tfalse\n", "1", "true", "YES", "on", "2", "other"):
                with self.subTest(value=value):
                    os.environ.pop("ALU_FIXTURE", None)
                    if value is not None:
                        os.environ["ALU_FIXTURE"] = value
                    expected = ''.join(str(int(hardware.env_set("ALU_FIXTURE", default))) for default in (False, True))
                    actual = subprocess.check_output([str(binary)], text=True)
                    self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
