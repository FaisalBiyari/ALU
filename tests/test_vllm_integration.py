# SPDX-License-Identifier: GPL-3.0-only
"""CPU tests for integration ownership and the preflight/failure boundary."""
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
import sys
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "wheel"))
from alu_attn import hardware, integration


class IntegrationPolicyTests(unittest.TestCase):
    def test_host_version(self):
        for version in ("0.34.0", "0.34.0+rocm", "0.34.0+rocm.7"):
            self.assertTrue(integration.host_supported(version))
        for version in (None, "", "0.33.0", "0.34.1", "0.34.0rc1", "0.34.0.dev1"):
            self.assertFalse(integration.host_supported(version))

    def test_compatibility_only_disables_every_component(self):
        with patch.dict(os.environ, {"ALU_PLATFORM_COMPAT_ONLY": "1", "ALU_FORCE": "1"}, clear=True):
            for part in hardware.PARTS:
                self.assertEqual(hardware.disabled_by(part), "ALU_PLATFORM_COMPAT_ONLY")
                self.assertFalse(hardware.part_forced(part))
            with patch.dict(os.environ, {"ALU_DISABLE": "1"}):
                self.assertEqual(hardware.disabled_by("BACKEND"), "ALU_DISABLE")

    def test_startup_once_concurrent(self):
        original = Mock(return_value=object())
        register = integration.startup_once(original)
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda _: register(), range(32)))
        original.assert_called_once_with()
        self.assertTrue(all(result is results[0] for result in results))

    def test_startup_failure_is_sticky(self):
        original = Mock(side_effect=ValueError("partial registration"))
        original.__name__ = "register"
        register = integration.startup_once(original)
        with self.assertRaises(ValueError):
            register()
        with self.assertRaisesRegex(RuntimeError, "restart process"):
            register()
        original.assert_called_once_with()

    def test_recursive_registration_rejected(self):
        @integration.startup_once
        def register():
            register()
        with self.assertRaisesRegex(RuntimeError, "recursive"):
            register()

    def test_existing_owner_preserved(self):
        host, alu = object(), object()
        registry = {"layer": host}
        self.assertFalse(integration.install_oot(registry, "layer", alu))
        self.assertIs(registry["layer"], host)
        self.assertTrue(integration.install_oot(registry, "new", alu))
        self.assertTrue(integration.install_oot(registry, "new", alu))

    def test_host_method_signature(self):
        class Host:
            def run(self, x, y=0):
                pass
        self.assertTrue(integration.method_compatible(Host, "run", 3))
        self.assertFalse(integration.method_compatible(Host, "run", 4))
        self.assertFalse(integration.method_compatible(Host, "missing", 1))

    def test_fallback_only_before_execution(self):
        host, native = Mock(return_value="host"), Mock(side_effect=RuntimeError("launch failed"))
        self.assertEqual(integration.call_eligible(False, native, host), "host")
        native.assert_not_called()
        host.reset_mock()
        with self.assertRaisesRegex(RuntimeError, "launch failed"):
            integration.call_eligible(True, native, host)
        host.assert_not_called()


class TorchIntegrationTests(unittest.TestCase):
    def setUp(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch unavailable")
        self.torch = torch

    def test_operator_schema_and_fake(self):
        torch = self.torch
        lib = integration.register_tensor_op("alu_test_c12", "pair(Tensor x) -> (Tensor, Tensor)",
                                              lambda x: (x + 1, x + 2),
                                              lambda x: (torch.empty_like(x), torch.empty_like(x)), "CPU")
        try:
            a, b = torch.ops.alu_test_c12.pair(torch.zeros(2, 3))
            self.assertTrue(torch.equal(a, torch.ones(2, 3)))
            self.assertTrue(torch.equal(b, torch.full((2, 3), 2.0)))
            a, b = torch.ops.alu_test_c12.pair(torch.empty(2, 3, device="meta"))
            self.assertEqual(a.shape, (2, 3))
            self.assertEqual(b.device.type, "meta")
            with self.assertRaisesRegex(RuntimeError, "refusing to replace"):
                integration.register_tensor_op("alu_test_c12", "pair(Tensor x) -> Tensor", lambda x: x, dispatch_key="CPU")
        finally:
            lib._destroy()

    def test_partial_registration_rollback(self):
        torch = self.torch
        with patch.object(torch.library, "register_fake", side_effect=RuntimeError("fake failure")):
            with self.assertRaisesRegex(RuntimeError, "fake failure"):
                integration.register_tensor_op("alu_test_c12_rollback", "op(Tensor x) -> Tensor",
                                               lambda x: x.clone(), lambda x: x.clone(), "CPU")
        lib = integration.register_tensor_op("alu_test_c12_rollback", "op(Tensor x) -> Tensor",
                                              lambda x: x.clone(), dispatch_key="CPU")
        lib._destroy()

    def test_compatibility_operator_rejects_before_launch(self):
        from alu_attn import torch_op
        q = self.torch.empty((1, 4, 8, 64), dtype=self.torch.float16)
        native = Mock()
        with patch.object(torch_op, "_native", native):
            self.assertEqual(torch_op._forward(q, q, q, 1.0, True).numel(), 0)
        native.fwd.assert_not_called()

    def test_compatibility_operator_propagates_native_failure(self):
        from alu_attn import torch_op
        torch = self.torch
        q = Mock(device=torch.device("cuda:0"), dtype=torch.float16, shape=(1, 4, 8, 64))
        q.dim.return_value = 4
        q.contiguous.return_value = q
        native = Mock()
        native.fwd.side_effect = RuntimeError("native launch failed")
        with patch.object(torch_op, "_native", native), patch.object(torch.cuda, "device", return_value=nullcontext()), patch.object(torch.cuda, "is_current_stream_capturing", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "native launch failed"):
                torch_op._forward(q, q, q, 1.0, True)
        native.fwd.assert_called_once()
        q.new_empty.assert_not_called()


if __name__ == "__main__":
    unittest.main()
