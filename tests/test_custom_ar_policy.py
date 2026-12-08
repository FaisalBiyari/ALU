# SPDX-License-Identifier: GPL-3.0-only
"""C16-F05: test final config and pre-construction collective safety on CPU."""
from enum import Enum
import importlib.util
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "wheel"))
from alu_attn.custom_ar_policy import custom_ar_blocker, enforce_config, agree_custom_ar
from alu_attn.quickreduce.protocol import CollectiveFailure, StageRejected


class Mode(Enum):
    NONE = 0
    PIECEWISE = 1
    FULL = 2
    FULL_DECODE_ONLY = 3
    FULL_AND_PIECEWISE = 4


def config(eager=True, mode=Mode.NONE, disabled=False, encoder=False):
    return NS(model_config=NS(enforce_eager=eager),
              compilation_config=NS(cudagraph_mode=mode, cudagraph_mm_encoder=encoder),
              parallel_config=NS(disable_custom_all_reduce=disabled))


class CustomARPolicyTests(unittest.TestCase):
    def setUp(self):
        clean = patch.dict(os.environ, {}, clear=True)
        clean.start()
        self.addCleanup(clean.stop)

    def test_explicit_eager_only(self):
        cfg = config()
        self.assertIsNone(enforce_config(cfg, enabled=True))
        self.assertFalse(cfg.parallel_config.disable_custom_all_reduce)
        for mode in Mode:
            for eager in (True, False, None):
                cfg = config(eager, mode)
                allowed = eager is True and mode is Mode.NONE
                self.assertEqual(enforce_config(cfg, enabled=True) is None, allowed)
                self.assertEqual(cfg.parallel_config.disable_custom_all_reduce, not allowed)

    def test_bf16_model_veto_even_when_forced(self):
        with patch.dict(os.environ, {"ALU_FORCE": "1", "ALU_FORCE_CUSTOM_AR": "1",
                                     "ALU_ALLOW_BF16_FP16_ATTENTION": "1"}):
            for dtype in ("torch.bfloat16", "bfloat16"):
                cfg = config()
                cfg.model_config.dtype = dtype
                self.assertIn("BF16", enforce_config(cfg, enabled=True))
                self.assertTrue(cfg.parallel_config.disable_custom_all_reduce)
            cfg = config()
            cfg.model_config.dtype = "torch.float16"
            self.assertIsNone(enforce_config(cfg, enabled=True))

    def test_unknown_and_encoder_modes_fail_closed(self):
        for cfg in (config(mode=None), config(mode="NONE"), config(encoder=True),
                    config(eager=1)):
            self.assertIsNotNone(enforce_config(cfg, enabled=True))
            self.assertTrue(cfg.parallel_config.disable_custom_all_reduce)
        self.assertIsNotNone(custom_ar_blocker(None, enabled=True))
        cfg = config()
        cfg.model_config = None
        self.assertIsNotNone(enforce_config(cfg, enabled=True))
        with self.assertRaisesRegex(RuntimeError, "unsupported host parallel"):
            enforce_config(NS(), enabled=True)

    def test_force_and_qr_graph_opt_in_cannot_override(self):
        with patch.dict(os.environ, {"ALU_FORCE": "1", "ALU_FORCE_CUSTOM_AR": "1",
                                     "ALU_QR_SERIALIZED_GRAPH": "1"}):
            cfg = config(False, Mode.FULL_DECODE_ONLY)
            self.assertIn("C16-F05", enforce_config(cfg, enabled=True))
            self.assertTrue(cfg.parallel_config.disable_custom_all_reduce)
            self.assertEqual(os.environ["ALU_QR_SERIALIZED_GRAPH"], "1")
            self.assertIsNone(enforce_config(config(), enabled=True))

    def test_disables_and_batch_invariance_are_authoritative(self):
        for name in ("ALU_DISABLE", "ALU_PLATFORM_COMPAT_ONLY", "ALU_DISABLE_CUSTOM_AR"):
            with patch.dict(os.environ, {name: "yes", "ALU_FORCE": "1"}):
                self.assertIn(name, enforce_config(config(), enabled=True))
        for cfg, enabled, batch in ((config(disabled=True), True, False),
                                    (config(), False, False), (config(), True, True)):
            self.assertIsNotNone(enforce_config(cfg, enabled=enabled, batch_invariant=batch))
            self.assertTrue(cfg.parallel_config.disable_custom_all_reduce)

    def test_unanimous_vote_and_rank_local_disable(self):
        for world in (2, 4, 8):
            for local_allowed in (True, False):
                def gather(vote):
                    return [vote] * world
                self.assertEqual(agree_custom_ar(gather, world, lambda: local_allowed), local_allowed)
            votes = [(True, True, "")] * world
            votes[-1] = (True, False, "")
            self.assertFalse(agree_custom_ar(lambda _: votes, world, lambda: True))

    def test_agreement_failure_is_fatal(self):
        for votes in ([(True, True, "")], [(True, True, ""), (True, 1, "")]):
            with self.assertRaises(CollectiveFailure):
                agree_custom_ar(lambda _: votes, 2, lambda: True)
        with self.assertRaises(CollectiveFailure):
            agree_custom_ar(Mock(side_effect=TimeoutError), 2, lambda: True)
        with self.assertRaises(StageRejected):
            agree_custom_ar(lambda _: [(True, True, ""), (False, None, "rank failure")],
                            2, lambda: True)


def load_source(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / "wheel/alu_attn" / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class HostBoundaryTests(unittest.TestCase):
    def setUp(self):
        clean = patch.dict(os.environ, {}, clear=True)
        clean.start()
        self.addCleanup(clean.stop)
        self.cfg = config()
        self.cap = {"CUSTOM_AR": {"enabled": True}, "TRITON_PIN": {"enabled": False},
                    "QUICK_REDUCE": {"enabled": True, "source": "wheel", "reason": "qr.so"}}
        self.ps = NS(_ENABLE_CUSTOM_ALL_REDUCE=True)
        def setter(enable):
            self.ps._ENABLE_CUSTOM_ALL_REDUCE = enable
        self.ps.set_custom_all_reduce = Mock(side_effect=setter)
        self.votes = None
        self.events = []
        self.backend_requests = []
        owner = self

        class HostPlatform:
            @classmethod
            def get_attn_backend_cls(cls, selected_backend, config, num_heads=None):
                owner.backend_requests.append((selected_backend, config, num_heads))
                return "host-attention"

            @classmethod
            def use_custom_allreduce(cls):
                return True  # disabled ALU path must not inherit this True
            @classmethod
            def check_and_update_config(cls, cfg):
                owner.events.append("host-config")
                return "host-result"

        class HostCommunicator:
            def __init__(self, cpu_group, device, device_group, unique_name, *args, **kwargs):
                owner.events.append("host-init")
                self.cpu_group = cpu_group
                self.device = device
                self.device_group = device_group
                self.world_size = 2
                self.use_custom_allreduce = owner.ps._ENABLE_CUSTOM_ALL_REDUCE
                self.ca_comm = object() if self.use_custom_allreduce else None
                self.qr_comm = self.aiter_ar_comm = None
                self.pynccl_comm = None
            def all_reduce(self, inp):
                owner.events.append("host-reduce")
                return inp
            def destroy(self):
                owner.events.append("host-destroy")

        def gather(values, vote, group):
            owner.events.append("vote")
            values[:] = owner.votes if owner.votes is not None else [vote, vote]

        vllm = ModuleType("vllm")
        vllm.envs = NS(VLLM_BATCH_INVARIANT=False)
        dist = NS(get_world_size=Mock(return_value=2), get_backend=Mock(return_value="gloo"),
                  all_gather_object=Mock(side_effect=gather), all_reduce=Mock())
        self.torch = NS(distributed=dist, cuda=NS(is_current_stream_capturing=Mock(return_value=False)))
        self.qr = Mock()
        self.qr.disabled = True
        self.qr_factory = Mock(return_value=self.qr)
        self.modules = {
            "vllm": vllm,
            "vllm.platforms.rocm": NS(RocmPlatform=HostPlatform),
            "vllm.distributed": NS(parallel_state=self.ps),
            "vllm.distributed.device_communicators.cuda_communicator": NS(CudaCommunicator=HostCommunicator),
            "vllm.config": NS(get_current_vllm_config_or_none=lambda: self.cfg),
            "vllm.logger": NS(init_logger=lambda _: Mock()),
            "alu_attn.quickreduce.quick_all_reduce": NS(QuickAllReduce=self.qr_factory),
            "torch": self.torch,
        }
        fake = patch.dict(sys.modules, self.modules)
        fake.start()
        self.addCleanup(fake.stop)
        self.platform = load_source("c16_test_platform", "alu_platform.py")
        self.communicator = load_source("c16_test_communicator", "communicator.py")
        self.platform.resolve_capability = lambda: self.cap
        self.communicator.resolve_capability = lambda: self.cap

    def test_platform_candidate_and_final_config_are_distinct(self):
        cls = self.platform.ALUPlatform
        self.assertTrue(cls.use_custom_allreduce())
        cfg = config(False, Mode.FULL_DECODE_ONLY)
        self.assertEqual(cls.check_and_update_config(cfg), "host-result")
        self.assertTrue(cfg.parallel_config.disable_custom_all_reduce)
        self.assertEqual(cfg.compilation_config.cudagraph_mode, Mode.FULL_DECODE_ONLY)
        self.assertFalse(cfg.model_config.enforce_eager)
        self.cap["CUSTOM_AR"]["enabled"] = False
        self.assertFalse(cls.use_custom_allreduce())
        self.assertEqual(cls.check_and_update_config(config()), "host-result")

    def test_bf16_attention_selector_delegates_even_with_opt_in(self):
        self.cap["BACKEND"] = {"enabled": True}
        self.torch.float16 = "torch.float16"
        self.torch.float32 = "torch.float32"
        self.torch.bfloat16 = "torch.bfloat16"
        with patch.dict(os.environ, {"ALU_FORCE": "1", "ALU_ALLOW_BF16_FP16_ATTENTION": "1"}):
            cls = self.platform.ALUPlatform
            for dtype, cache in (("torch.bfloat16", "auto"), ("torch.float16", "bfloat16")):
                selector = NS(dtype=dtype, kv_cache_dtype=cache, head_size=128)
                self.assertEqual(cls.get_attn_backend_cls(None, selector), "host-attention")
                slot = NS(name="CUSTOM", get_path=lambda: self.platform._ALU_BACKEND_QUALNAME)
                self.assertEqual(cls.get_attn_backend_cls(slot, selector), "host-attention")
                self.assertIsNone(self.backend_requests[-1][0])

    def test_disabled_or_ineligible_custom_slot_delegates_to_auto_host(self):
        cls = self.platform.ALUPlatform
        self.torch.float16 = "torch.float16"
        self.torch.float32 = "torch.float32"
        register = Mock(side_effect=AssertionError("disabled ALU backend imported"))
        slot = NS(name="CUSTOM", get_path=lambda: self.platform._ALU_BACKEND_QUALNAME)
        empty = NS(name="CUSTOM", value=None, is_overridden=lambda: False,
                   get_path=Mock(side_effect=ValueError("unregistered")))
        with patch.dict(sys.modules, {"alu_attn.vllm_backend": NS(ensure_backend_registered=register)}):
            for enabled, mm in ((False, False), (True, True)):
                self.cap["BACKEND"] = {"enabled": enabled}
                selector = NS(dtype=self.torch.float16, head_size=512, kv_cache_dtype="auto",
                              use_mm_prefix=mm)
                for requested in (None, slot, empty):
                    self.assertEqual(cls.get_attn_backend_cls(requested, selector, 8), "host-attention")
                    self.assertEqual(self.backend_requests[-1], (None, selector, 8))
            register.assert_not_called()

    def test_foreign_custom_and_explicit_triton_ownership_preserved(self):
        cls = self.platform.ALUPlatform
        self.cap["BACKEND"] = {"enabled": True}
        selector = NS(dtype="float16", head_size=256)
        register = Mock(side_effect=AssertionError("foreign backend intercepted"))
        foreign = NS(name="CUSTOM", get_path=lambda: "other.backend.Attention")
        triton = NS(name="TRITON_ATTN")
        broken = NS(name="CUSTOM", value=None, is_overridden=lambda: True,
                    get_path=Mock(side_effect=ValueError("invalid foreign override")))
        with patch.dict(sys.modules, {"alu_attn.vllm_backend": NS(ensure_backend_registered=register)}):
            for slot in (foreign, triton):
                self.assertEqual(cls.get_attn_backend_cls(slot, selector), "host-attention")
                self.assertIs(self.backend_requests[-1][0], slot)
            with self.assertRaisesRegex(ValueError, "invalid foreign override"):
                cls.get_attn_backend_cls(broken, selector)
            register.assert_not_called()

    def test_native_custom_selection_and_registration_failure(self):
        cls = self.platform.ALUPlatform
        self.cap["BACKEND"] = {"enabled": True}
        self.torch.float16 = "torch.float16"
        self.torch.float32 = "torch.float32"
        slot = NS(name="CUSTOM", get_path=lambda: self.platform._ALU_BACKEND_QUALNAME)
        selector = NS(dtype=self.torch.float16, head_size=512, kv_cache_dtype="auto")
        register = Mock(return_value=True)
        with patch.dict(sys.modules, {"alu_attn.vllm_backend": NS(ensure_backend_registered=register)}):
            self.assertEqual(cls.get_attn_backend_cls(slot, selector), self.platform._ALU_BACKEND_QUALNAME)
            self.assertFalse(self.backend_requests)
            register.return_value = False
            self.assertEqual(cls.get_attn_backend_cls(slot, selector), "host-attention")
            self.assertIsNone(self.backend_requests[-1][0])

    def test_bf16_host_config_does_not_set_first_config_tuning(self):
        self.cap["TRITON_PIN"]["enabled"] = True
        self.cfg.model_config.dtype = "torch.bfloat16"
        self.assertEqual(self.platform.ALUPlatform.check_and_update_config(self.cfg), "host-result")
        self.assertTrue(self.cfg.parallel_config.disable_custom_all_reduce)
        self.assertNotIn("VLLM_TRITON_FORCE_FIRST_CONFIG", os.environ)
        self.cfg = config()
        self.cfg.model_config.dtype = "torch.float16"
        self.platform.ALUPlatform.check_and_update_config(self.cfg)
        self.assertEqual(os.environ["VLLM_TRITON_FORCE_FIRST_CONFIG"], "1")

    def test_graph_vote_precedes_host_allocation_and_host_fallback(self):
        self.cfg = config(False, Mode.FULL_AND_PIECEWISE)
        c = self.communicator.AluCommunicator("cpu", "gpu", "device", "tp:0")
        self.assertEqual(self.events, ["vote", "host-init"])
        self.ps.set_custom_all_reduce.assert_called_once_with(False)
        self.assertFalse(c.use_custom_allreduce)
        self.assertIsNone(c.ca_comm)
        self.qr_factory.assert_called_once()
        self.assertTrue(self.qr_factory.call_args.kwargs["force_gfx1030"])
        inp = object()
        self.torch.cuda.is_current_stream_capturing.return_value = True
        self.assertIs(c.all_reduce(inp), inp)
        self.assertEqual(self.events[-1], "host-reduce")

    def test_qr_observation_reports_actual_submission_and_close_once(self):
        self.torch.distributed.get_rank = Mock(return_value=0)
        self.cfg = config(disabled=True)
        self.qr.disabled = False
        self.qr._peer_mode = True
        self.qr._peer_probe_rounds = 4
        self.qr._gather = lambda vote: [vote,vote]
        self.qr.world = 2
        self.qr.should_quick_allreduce.return_value = True
        self.qr.quick_all_reduce.return_value = "native-result"
        with patch.dict(os.environ, {"ALU_QR_QUALIFICATION_EVIDENCE":"1",
                                     "ALU_CI_ISOLATED_RUNNER":"1"}):
            with patch("builtins.print") as output:
                c = self.communicator.AluCommunicator("cpu","gpu","device","tp:0")
                inp = NS(dtype="torch.float16")
                self.assertEqual(c.all_reduce(inp),"native-result")
                self.assertEqual(c.all_reduce(inp),"native-result")
                self.torch.cuda.is_current_stream_capturing.return_value = True
                self.assertEqual(c.all_reduce(inp),"native-result")
                c.destroy()
        import json
        rows = [json.loads(call.args[0].split("ALU_C16_QR_EVIDENCE ",1)[1])
                for call in output.call_args_list]
        self.assertEqual([r["event"] for r in rows],
                         ["init","native-eager","native-capture","close"])
        self.assertTrue(all(r["route"]=="peer-link" and r["probes"]==4 and
                            r["host_custom_ar"] is False and r["rank"]==0 for r in rows))

    def test_eager_preserved_and_unexpected_capture_rejected(self):
        c = self.communicator.AluCommunicator("cpu", "gpu", "device", "tp:0")
        self.assertTrue(c.use_custom_allreduce)
        self.ps.set_custom_all_reduce.assert_not_called()
        inp = object()
        self.assertIs(c.all_reduce(inp), inp)
        self.torch.cuda.is_current_stream_capturing.return_value = True
        with self.assertRaisesRegex(RuntimeError, "eager-only"):
            c.all_reduce(inp)

    def test_peer_veto_precedes_host_init(self):
        self.votes = [(True, True, ""), (True, False, "")]
        c = self.communicator.AluCommunicator("cpu", "gpu", "device", "tp:0")
        self.assertEqual(self.events, ["vote", "host-init"])
        self.assertFalse(c.use_custom_allreduce)

    def test_failed_vote_does_not_construct_host(self):
        self.torch.distributed.all_gather_object.side_effect = TimeoutError("lost peer")
        with self.assertRaises(CollectiveFailure):
            self.communicator.AluCommunicator("cpu", "gpu", "device", "tp:0")
        self.assertNotIn("host-init", self.events)
        self.qr_factory.assert_not_called()


if __name__ == "__main__":
    unittest.main()
