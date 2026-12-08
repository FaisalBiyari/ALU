# SPDX-License-Identifier: GPL-3.0-only
"""Exercise the actual QuickReduce constructor with mocked host/native boundaries."""
import importlib.util
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "wheel"))
import torch
from alu_attn.quickreduce.protocol import CollectiveFailure


class PeerRouteTests(unittest.TestCase):
    def setUp(self):
        clean = patch.dict(os.environ, {}, clear=True)
        clean.start()
        self.addCleanup(clean.stop)
        self.cfg = NS(model_config=NS(dtype=torch.float16, enforce_eager=True))
        self.host = NS(visible_device_id_to_physical_device_id=Mock(return_value=4),
                       is_fully_connected=Mock(return_value=False))
        self.module = NS(QR_LIFECYCLE_ABI=4, qr_device_identity=Mock(return_value="0000:01:00.0"),
                         qr_max_size=Mock(return_value=400000),
                         qr_2shot_threshold=Mock(return_value=16384),
                         qr_peer_access=Mock(return_value=True),
                         qr_peer_probe=Mock(return_value=True), qr_diag=Mock(return_value=[4]))
        self.native = Mock(module=self.module, path="fixture.so")
        self.native.stage.return_value = 42
        self.native.my_handle.return_value = "self-handle"
        self.vllm = ModuleType("vllm")
        self.vllm.envs = NS(VLLM_BATCH_INVARIANT=False)
        fake = patch.dict(sys.modules, {
            "vllm": self.vllm,
            "vllm.logger": NS(init_logger=lambda _: Mock()),
            "vllm.platforms": NS(current_platform=self.host),
            "vllm.config": NS(get_current_vllm_config_or_none=lambda: self.cfg),
        })
        fake.start()
        self.addCleanup(fake.stop)
        spec = importlib.util.spec_from_file_location("qr_peer_fixture",
            ROOT / "wheel/alu_attn/quickreduce/quick_all_reduce.py")
        self.qr = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.qr)
        self.qr._NativeQR = Mock(return_value=self.native)
        self.qr.eligible_device_index = Mock(return_value=0)
        self.qr.dist = NS(get_rank=lambda **_: 0, get_world_size=lambda **_: 2,
                          get_backend=lambda _: "gloo", all_gather_object=self.gather)
        self.mixed = False
        self.rounds = 0

    def gather(self, votes, vote, group):
        self.rounds += 1
        ok, value, detail = vote
        other = vote
        if ok and isinstance(value, tuple) and len(value) == 7:
            other = (True, (value[0], 7, "0000:02:00.0", *value[3:]), "")
        elif self.rounds == 2 and ok and self.mixed:
            other = (True, not value, "")
        elif ok and value == "self-handle":
            other = (True, "other-handle", "")
        votes[:] = [vote, other]

    def enable(self):
        os.environ.update(ALU_QR_ALLOW_PCIE="1", ALU_CI_ISOLATED_RUNNER="1")

    def construct(self, **kwargs):
        return self.qr.QuickAllReduce(object(), device=0, force_gfx1030=True,
                                      gfx1030_so_path="fixture.so",
                                      require_eager_config=True, **kwargs)

    def test_default_host_path_is_unchanged_and_force_cannot_bypass(self):
        os.environ["ALU_FORCE"] = "1"
        self.assertTrue(self.construct().disabled)
        self.host.is_fully_connected.assert_called_once_with([4, 7])
        self.native.stage.assert_not_called()
        self.module.qr_peer_access.assert_not_called()
        self.host.is_fully_connected.return_value = True
        self.rounds = 0
        qr = self.construct()
        self.assertFalse(qr.disabled)
        self.assertFalse(qr._peer_mode)
        self.native.stage.assert_called_once_with(0, 2, 327680, 0, 16384, False, False)
        self.module.qr_peer_probe.assert_not_called()
        qr.close()

    def test_peer_route_bypasses_only_host_predicate_and_probes_all_rounds(self):
        self.enable()
        qr = self.construct()
        self.assertFalse(qr.disabled)
        self.assertTrue(qr._peer_mode)
        self.assertEqual(qr._peer_probe_rounds, 4)
        self.host.is_fully_connected.assert_not_called()
        self.module.qr_peer_access.assert_called_once_with(0, ["0000:01:00.0", "0000:02:00.0"])
        self.native.stage.assert_called_once_with(0, 2, 327680, 0, 16384, False, True)
        self.native.bind_peers.assert_called_once_with(42, ["self-handle", "other-handle"])
        self.assertEqual([args.args for args in self.module.qr_peer_probe.call_args_list],
                         [(42, r) for r in range(1, 5)])
        qr.close()

    def test_peer_policy_missing_isolation_mixed_or_non_tp(self):
        os.environ["ALU_QR_ALLOW_PCIE"] = "1"
        self.assertTrue(self.construct().disabled)
        self.enable()
        self.rounds = 0
        self.mixed = True
        self.assertTrue(self.construct().disabled)
        self.rounds = 0
        self.mixed = False
        self.assertTrue(self.construct(allow_peer_link=False).disabled)
        self.native.stage.assert_not_called()
        self.module.qr_peer_access.assert_not_called()

    def test_peer_direction_failure_never_allocates(self):
        self.enable()
        self.module.qr_peer_access.return_value = False
        self.assertTrue(self.construct().disabled)
        self.native.stage.assert_not_called()
        self.module.qr_peer_probe.assert_not_called()

    def test_logical_probe_failure_releases_in_order(self):
        self.enable()
        self.module.qr_peer_probe.side_effect = [True, False]
        qr = self.construct()
        self.assertTrue(qr.disabled)
        self.assertEqual(qr._peer_probe_rounds, 1)
        self.assertEqual([call[0] for call in self.native.method_calls],
                         ["stage", "my_handle", "bind_peers", "quiesce", "close_peers", "discard"])

    def test_device_probe_failure_is_fatal_without_freeing_exporter(self):
        self.enable()
        self.module.qr_peer_probe.side_effect = RuntimeError("device fault")
        with self.assertRaises(CollectiveFailure):
            self.construct()
        self.native.close_peers.assert_not_called()
        self.native.discard.assert_not_called()

    def test_disable_precision_and_graph_guards_still_win(self):
        self.enable()
        for name in ("ALU_DISABLE", "ALU_PLATFORM_COMPAT_ONLY", "ALU_DISABLE_QUICK_REDUCE",
                     "VLLM_BATCH_INVARIANT"):
            with patch.dict(os.environ, {name: "1", "ALU_FORCE": "1"}):
                self.assertTrue(self.construct().disabled)
        self.cfg.model_config.dtype = torch.bfloat16
        self.assertTrue(self.construct().disabled)
        self.cfg.model_config.dtype = torch.float16
        self.cfg.model_config.enforce_eager = False
        self.assertTrue(self.construct().disabled)
        self.native.stage.assert_not_called()


if __name__ == "__main__":
    unittest.main()
