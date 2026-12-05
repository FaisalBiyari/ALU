# SPDX-License-Identifier: GPL-3.0-only
"""Host-only ownership checks; no torch or vLLM required."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "wheel"))
from alu_attn.concurrency import plan_decode, validate_workspace_use


class WorkspaceOwnershipTests(unittest.TestCase):
    def test_same_stream_eager(self):
        validate_workspace_use(owner_stream=7, current_stream=7,
                               capturing=False, serialized_graph=False)

    def test_reject_cross_stream(self):
        for capturing in (False, True):
            with self.assertRaisesRegex(RuntimeError, "different stream"):
                validate_workspace_use(owner_stream=7, current_stream=8,
                                       capturing=capturing, serialized_graph=True)

    def test_reject_unbound_workspace(self):
        with self.assertRaises(RuntimeError):
            validate_workspace_use(owner_stream=None, current_stream=0,
                                   capturing=False, serialized_graph=False)

    def test_capture_requires_explicit_contract(self):
        with self.assertRaisesRegex(RuntimeError, "explicit"):
            validate_workspace_use(owner_stream=7, current_stream=7,
                                   capturing=True, serialized_graph=False)
        validate_workspace_use(owner_stream=7, current_stream=7,
                               capturing=True, serialized_graph=True)

    def test_workspace_plans_include_graph_padding(self):
        plan = plan_decode(128, 6, 2, 128, 8192, 72, 4)
        self.assertEqual(plan.query_rows, 128)
        self.assertEqual(plan.scratch_elements, 128 * 6 * 4 * 130)


if __name__ == "__main__":
    unittest.main()
