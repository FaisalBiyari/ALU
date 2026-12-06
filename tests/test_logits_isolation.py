# SPDX-License-Identifier: GPL-3.0-only
"""CPU regressions for independent LM-head control and parent policy."""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "wheel"), str(ROOT / "addons")]
from alu_attn import hardware
from alu_qwen3827 import logits


class LogitsIsolationTests(unittest.TestCase):
    def test_child_disable_keeps_gemm_parent_eligible(self):
        with patch.dict(os.environ, {"ALU_DISABLE_LOGITS": "1", "ALU_FORCE_GEMM": "1"}, clear=True):
            self.assertTrue(logits.logits_disabled())
            self.assertFalse(hardware.part_disabled("GEMM"))
            self.assertTrue(hardware.part_forced("GEMM"))
            self.assertFalse(logits.register_logits_processor())

    def test_parent_controls_override_child_and_force(self):
        for name in ("ALU_DISABLE", "ALU_DISABLE_GEMM", "ALU_PLATFORM_COMPAT_ONLY",
                     "VLLM_BATCH_INVARIANT"):
            with self.subTest(name=name), patch.dict(os.environ,
                    {name: "1", "ALU_DISABLE_LOGITS": "0", "ALU_FORCE_GEMM": "1",
                     "ALU_ALLOW_FP16_LOGITS": "1"}, clear=True):
                self.assertTrue(logits.logits_disabled())
                self.assertFalse(logits.register_logits_processor())

    def test_disabled_head_uses_exact_super_before_touching_inputs(self):
        class Host:
            def _apply_head(self, head, hidden, bias):
                return "host"
        cls = logits.make_oot_logits_processor(Host)
        with patch.dict(os.environ, {"ALU_DISABLE_LOGITS": "1"}, clear=True), \
             patch.object(logits._gemm_mod, "_cap", side_effect=AssertionError("native gate touched")):
            self.assertEqual(cls()._apply_head(None, None, None), "host")
        with patch.dict(os.environ, {"ALU_DISABLE_LOGITS": "0"}, clear=True):
            self.assertFalse(logits.logits_disabled())


if __name__ == "__main__":
    unittest.main()
