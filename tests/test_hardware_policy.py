# SPDX-License-Identifier: GPL-3.0-only
"""CPU-only architecture policy tests; no GPU, torch or vLLM required."""
import os
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "wheel"))
sys.path.insert(0, str(ROOT / "addons"))
from alu_attn.hardware import eligible_device_index, inspect_hardware, normalize_arch, require_gfx1030


def fake_torch(arches, *, hip="fixture", available=True):
    def device(value):
        kind, _, index = str(value).partition(":")
        return types.SimpleNamespace(type=kind, index=int(index) if index else None)
    cuda = types.SimpleNamespace(
        is_available=Mock(return_value=available),
        device_count=Mock(return_value=len(arches)),
        get_device_properties=Mock(side_effect=lambda i: types.SimpleNamespace(gcnArchName=arches[i])),
        get_device_capability=Mock(return_value=(10, 3)),
        current_device=Mock(return_value=1),
    )
    torch = types.ModuleType("torch")
    torch.version = types.SimpleNamespace(hip=hip)
    torch.cuda = cuda
    torch.device = device
    return torch


class HardwareTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {}, clear=True)
        env.start()
        self.addCleanup(env.stop)

    def test_exact_target_with_feature_qualifiers(self):
        torch = fake_torch(["gfx1030", "gfx1030:xnack-", "GFX1030:sramecc+"])
        with patch.dict(sys.modules, {"torch": torch}):
            result = inspect_hardware()
            self.assertTrue(result.eligible)
            self.assertEqual(result.architectures, ("gfx1030",) * 3)
            self.assertEqual(torch.cuda.get_device_properties.call_count, 3)
            torch.cuda.get_device_capability.assert_not_called()
            self.assertTrue(require_gfx1030().eligible)

    def test_other_targets_unknown_and_substrings_fail_closed(self):
        for arch in ("gfx1032", "gfx1010", "gfx1100", "gfx1200", "gfx90a", "gfx942", "", None, "notgfx1030", "gfx10300"):
            with self.subTest(arch=arch), patch.dict(sys.modules, {"torch": fake_torch([arch])}):
                self.assertFalse(inspect_hardware().eligible)
                with self.assertRaisesRegex(RuntimeError, "native kernels unavailable"):
                    require_gfx1030()

    def test_mixed_visible_devices_rejected_in_both_orders(self):
        for arches in (["gfx1030", "gfx90a"], ["gfx90a", "gfx1030"], ["gfx1030", None]):
            with self.subTest(arches=arches), patch.dict(sys.modules, {"torch": fake_torch(arches)}):
                self.assertFalse(inspect_hardware().eligible)
                self.assertIsNone(eligible_device_index(0))

    def test_cuda_only_and_missing_devices(self):
        for torch in (fake_torch(["gfx1030"], hip=None), fake_torch(["gfx1030"], available=False), fake_torch([])):
            with self.subTest(torch=torch), patch.dict(sys.modules, {"torch": torch}):
                self.assertFalse(inspect_hardware().eligible)
                torch.cuda.get_device_properties.assert_not_called()

    def test_failed_probe(self):
        torch = fake_torch(["gfx1030"])
        torch.cuda.get_device_properties.side_effect = RuntimeError("fixture")
        with patch.dict(sys.modules, {"torch": torch}):
            self.assertFalse(inspect_hardware().eligible)
            self.assertIn("detection failed", inspect_hardware().reason)
        with patch.dict(sys.modules, {"torch": None}):
            self.assertFalse(inspect_hardware().eligible)

    def test_isa_overrides_rejected_before_probing(self):
        for key in ("HSA_OVERRIDE_GFX_VERSION", "HSA_OVERRIDE_GFX_VERSION_1"):
            with self.subTest(key=key), patch.dict(os.environ, {key: "10.3.0"}):
                torch = fake_torch(["gfx1030"])
                with patch.dict(sys.modules, {"torch": torch}):
                    self.assertFalse(inspect_hardware().eligible)
                    self.assertIn("override", inspect_hardware().reason)
                    torch.cuda.is_available.assert_not_called()

    def test_selected_ordinal_must_be_visible_rocm_device(self):
        with patch.dict(sys.modules, {"torch": fake_torch(["gfx1030", "gfx1030"])}):
            for device, expected in ((0, 0), ("cuda:1", 1), ("cuda", 1), (None, 1),
                                     ("cpu", None), (-1, None), (2, None), (True, None)):
                with self.subTest(device=device):
                    self.assertEqual(eligible_device_index(device), expected)

    def test_architecture_normalization(self):
        self.assertEqual(normalize_arch(" gfx1030:xnack- "), "gfx1030")
        self.assertEqual(normalize_arch("gfx1030-other"), "")
        self.assertEqual(normalize_arch(None), "")


class RegistrationHardwareTests(unittest.TestCase):
    """Exercise the real policy modules with fake device probes."""

    setUp = HardwareTests.setUp

    def test_platform_rejects_force_on_mixed_devices(self):
        from alu_attn import platform
        torch = fake_torch(["gfx1030", "gfx1100"])
        with patch.dict(sys.modules, {"torch": torch}), \
             patch.dict(os.environ, {"ALU_FORCE": "1", "ALU_FORCE_BACKEND": "1"}), \
             patch.object(platform, "_backend_binary_available") as backend, \
             patch.object(platform, "_qr_binary_available") as qr:
            cap = platform.resolve_capability()
            self.assertTrue(all(not cap[part]["enabled"] for part in platform._BASE_PARTS))
            self.assertIsNone(platform.platform_qualname())
            backend.assert_not_called()
            qr.assert_not_called()

    def test_platform_accepts_only_eligible_devices(self):
        from alu_attn import platform
        torch = fake_torch(["gfx1030", "gfx1030:xnack-"])
        with patch.dict(sys.modules, {"torch": torch}), \
             patch.object(platform, "_backend_binary_available", return_value=(True, "ok")), \
             patch.object(platform, "_qr_binary_available", return_value=(True, "fixture.so")):
            cap = platform.resolve_capability()
            self.assertTrue(all(cap[part]["enabled"] for part in platform._BASE_PARTS))
            self.assertEqual(platform.platform_qualname(), platform._ALU_PLATFORM_QUALNAME)

    def test_master_disable_does_not_probe_hardware(self):
        from alu_attn import platform
        torch = fake_torch(["gfx1030"])
        with patch.dict(sys.modules, {"torch": torch}), \
             patch.dict(os.environ, {"ALU_DISABLE": "1", "ALU_FORCE": "1"}):
            cap = platform.resolve_capability()
            self.assertTrue(all(not cap[part]["enabled"] for part in platform._BASE_PARTS))
            torch.cuda.is_available.assert_not_called()

    def test_addon_force_cannot_enable_incompatible_device(self):
        from alu_attn import platform
        from alu_qwen3827 import policy
        with patch.dict(sys.modules, {"torch": fake_torch(["gfx90a"])}), \
             patch.dict(os.environ, {"ALU_FORCE": "1", "ALU_FORCE_GEMM": "1"}), \
             patch.object(platform, "_backend_binary_available") as backend:
            cap = policy.resolve_addon_capability()
            self.assertFalse(cap["base_on"])
            self.assertTrue(all(not cap[part]["enabled"] for part in policy._ADDON_PARTS))
            backend.assert_not_called()

    def test_w4a16_ineligible_before_vllm_or_extension_loading(self):
        from alu_attn.w4a16 import plugin
        for arches in (["gfx1032"], ["gfx1030", "gfx90a"], [None]):
            with self.subTest(arches=arches), \
                 patch.dict(sys.modules, {"torch": fake_torch(arches), "vllm": None}), \
                 patch.dict(os.environ, {"ALU_FORCE": "1", "ALU_FORCE_W4A16": "1"}), \
                 patch.object(plugin.importlib.util, "spec_from_file_location") as loader:
                plugin.register()
                loader.assert_not_called()


if __name__ == "__main__":
    unittest.main()
