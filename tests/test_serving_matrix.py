# SPDX-License-Identifier: GPL-3.0-only
"""Serving matrix CPU contracts; fake replies, no GPU or vLLM imports."""
import copy
import json
import os
import shutil
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_serving_matrix as m


class ServingMatrixTests(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.path = Path(t.name) / "plan.json"
        self.plan = {"schema": 1, "models": {"q": {
            "path": "/local/model", "int4": True, "language_model_only": True,
            "files": {"config.json": "a"*64, "model.safetensors": "b"*64}}},
            "cells": [{"id": "S01", "model": "q", "tp": 4, "graphs": True,
                       "profile": "tuned", "max_len": 8192, "gmu": .85,
                       "max_seqs": 3, "mbt": 8192,
                       "arms": ["compat", "active", "custom-ar-disabled"]}]}

    def read(self, plan):
        self.path.write_text(json.dumps(plan))
        return m.read_plan(self.path, 4)

    def response(self):
        return {"choices": [{"token_ids": [7, 8], "prompt_token_ids": [1, 2, 3], "finish_reason": "length",
                             "logprobs": {"token_logprobs": [-.5, -.25]},
                             "prompt_logprobs": [None, {"2": {"logprob": -.75}},
                                                 {"3": {"logprob": -1.25}}]}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2}}

    def test_plan_requires_matching_arms_and_unique_ids(self):
        self.assertEqual(self.read(self.plan), self.plan)
        for key, value in (("tp", True), ("tp", 3), ("gmu", float("nan")),
                           ("graphs", "yes"), ("max_seqs", 1),
                           ("arms", ["active"]), ("arms", ["compat", "active", "active"]),
                           ("arms", ["compat", "active", "unknown"])):
            plan = copy.deepcopy(self.plan)
            plan["cells"][0][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                self.read(plan)
        plan = copy.deepcopy(self.plan)
        plan["cells"].append(plan["cells"][0])
        with self.assertRaises(ValueError):
            self.read(plan)

    def test_bf16_requires_matched_unquantized_qualification(self):
        plan = copy.deepcopy(self.plan)
        cell = plan["cells"][0]
        cell.update(dtype="bfloat16", profile="qualification", arms=["compat","active"])
        with self.assertRaisesRegex(ValueError, "BF16"):
            self.read(plan)
        plan["models"]["q"]["int4"] = False
        self.assertEqual(self.read(plan), plan)
        args = m.launcher_args(cell, plan["models"]["q"], self.path.parent, 18080)
        self.assertEqual(args[args.index("--dtype")+1], "bfloat16")
        self.assertNotIn("--int4", args)
        cell["profile"] = "tuned"
        with self.assertRaisesRegex(ValueError, "BF16"):
            self.read(plan)
        cell["profile"] = "qualification"
        cell["arms"].append("gemm-disabled")
        with self.assertRaisesRegex(ValueError, "BF16"):
            self.read(plan)

    def test_explicit_qr_arms_require_matching_fp16_qualification(self):
        plan = copy.deepcopy(self.plan)
        cell = plan["cells"][0]
        cell.update(profile="qualification", arms=["compat", "active", "qr-reference", "qr-peer-link"])
        self.assertEqual(self.read(plan), plan)
        from qualification_policy import QR_ROUTES
        self.assertEqual(m.arm_controls(cell,"qr-peer-link")["ALU_QR_ALLOW_PCIE"], "1")
        self.assertEqual(m.arm_controls(cell,"qr-peer-link")["ALU_QR_SERIALIZED_GRAPH"], "1")
        self.assertEqual(m.arm_controls(cell,"qr-reference")["ALU_DISABLE_QUICK_REDUCE"], "1")
        self.assertEqual(m.arm_controls(cell,"qr-reference")["ALU_DISABLE_CUSTOM_AR"], "1")
        self.assertEqual(m.arm_controls(cell,"active"), {})
        cell["graphs"] = False
        self.assertEqual(m.arm_controls(cell,"qr-peer-link")["ALU_QR_SERIALIZED_GRAPH"], "0")
        for key,value in (("tp",1),("tp",8),("profile","tuned"),
                          ("arms",["compat","active","qr-peer-link"]),
                          ("arms",["compat","active","qr-peer-link","qr-reference"]),
                          ("arms",["compat","active","qr-reference"])):
            bad=copy.deepcopy(plan)
            bad["cells"][0][key]=value
            with self.assertRaises(ValueError):
                self.read(bad)

    def test_gemma_lds_head_size_contract(self):
        plan = copy.deepcopy(self.plan)
        plan["models"]["q"]["int4"] = False
        cell = plan["cells"][0]
        cell.update(profile="qualification", arms=["compat", "active"], lds_head_sizes=[256, 512])
        self.assertEqual(self.read(plan), plan)
        for invalid in ([], [256, 256], [64], [True], "256,512", [256.0, 512]):
            cell["lds_head_sizes"] = invalid
            with self.assertRaises(ValueError):
                self.read(plan)
        cell["lds_head_sizes"] = [256, 512]
        cell["profile"] = "tuned"
        with self.assertRaises(ValueError):
            self.read(plan)

    def test_single_arm_diagnostic_boundaries(self):
        plan = copy.deepcopy(self.plan)
        self.assertIsNone(m.select_single_arm(plan, []))
        cell = plan["cells"][0]
        with self.assertRaises(ValueError):
            m.select_single_arm(plan, ["S01"], "active")
        plan["models"]["q"]["int4"] = False
        cell.update(profile="qualification", arms=["compat", "active"])
        self.assertEqual(m.select_single_arm(plan, ["S01"], "active"), "active")
        self.assertEqual(m.select_single_arm(plan, ["S01"], "compat"), "compat")
        for cells in ([], ["S01", "S01"], ["missing"]):
            with self.assertRaises(ValueError):
                m.select_single_arm(plan, cells, "active")
        with self.assertRaises(ValueError):
            m.select_single_arm(plan, ["S01"], bf16_arm="active")
        cell["dtype"] = "bfloat16"
        self.assertEqual(m.select_single_arm(plan, ["S01"], bf16_arm="active"), "active")
        with self.assertRaises(ValueError):
            m.select_single_arm(plan, ["S01"], "active", "compat")
        cell["arms"].append("gemm-disabled")
        with self.assertRaises(ValueError):
            m.select_single_arm(plan, ["S01"], "active")

    def test_plan_hash_matches_exact_parsed_bytes(self):
        self.read(self.plan)
        self.assertEqual(m.read_plan(self.path, 4, m.digest(self.path)), self.plan)
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            m.read_plan(self.path, 4, "0"*64)

    def test_exact_model_inventory_and_hash(self):
        root = self.path.parent
        (root / "config.json").write_text("{}")
        (root / "model.safetensors").write_bytes(b"fixture")
        model = dict(self.plan["models"]["q"], path=str(root), files={
            n: m.digest(root / n) for n in ("config.json", "model.safetensors")})
        self.assertEqual(m.verify_model(model), root)
        (root / "model.safetensors").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            m.verify_model(model)
        (root / "extra.py").touch()
        with self.assertRaisesRegex(ValueError, "inventory drift"):
            m.verify_model(model)

    def test_completion_and_numeric_comparison(self):
        x = m.parse_completion(self.response(), [1, 2, 3])
        self.assertEqual(x["token_ids"], [7, 8])
        y = copy.deepcopy(x)
        y["prompt_logprobs"][1] -= 2.5
        summary = m.compare_pair({"short": x}, {"short": y})
        self.assertEqual(summary["token_divergences"], [])
        self.assertEqual(summary["prompt_logprob_delta_nats"]["max_abs"], 2.5)
        self.assertEqual(summary["prompt_logprob_delta_nats"]["above_0_5"], 1)
        self.assertEqual(summary["numerical_equivalence"], "bounded-logprob-gate-failed")
        self.assertEqual(summary["gate"]["status"], "failed")
        self.assertEqual(summary["worst_prompt_positions"][0]["token_id"], 3)
        self.assertEqual(summary["worst_prompt_positions"][0]["position"], 2)
        self.assertEqual(m.compare_pair({"short": x}, {"short": x})["gate"]["status"], "passed")
        y["token_ids"] = [7, 9]
        summary = m.compare_pair({"short": x}, {"short": y})
        self.assertEqual(summary["token_divergences"], ["short"])
        self.assertEqual(summary["generated_logprob_delta_nats_identical_histories"]["count"], 0)
        with self.assertRaises(ValueError):
            m.compare_pair({"short": x}, {"different": y})

    def test_invariant_exactness_and_prompt_identity(self):
        x = m.parse_completion(self.response(), [1, 2, 3])
        y = copy.deepcopy(x)
        y["prompt_logprobs"][0] -= .00001
        self.assertEqual(m.compare_pair({"short": x}, {"short": y})["gate"]["status"], "passed")
        self.assertEqual(m.compare_pair({"short": x}, {"short": y}, strict=True)["gate"]["status"], "failed")
        y["prompt_token_ids"][1] = 99
        with self.assertRaisesRegex(ValueError, "misaligned prompt token IDs"):
            m.compare_pair({"short": x}, {"short": y})
        plan = copy.deepcopy(self.plan)
        plan["cells"][0]["arms"].append("invariant-active")
        with self.assertRaisesRegex(ValueError, "requires both"):
            self.read(plan)

    def test_response_fails_on_nan_missing_ids_and_wrong_accounting(self):
        for key, value in (("token_ids", None), ("token_ids", [True, 8]),
                           ("prompt_token_ids", [1, 2, 9]), ("prompt_token_ids", None),
                           ("finish_reason", "abort"), ("prompt_logprobs", []),
                           ("logprobs", {"token_logprobs": [-.5, float("nan")]}),
                           ("logprobs", {"token_logprobs": [-.5, float("-inf")]})):
            data = self.response()
            data["choices"][0][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                m.parse_completion(data, [1, 2, 3])
        data = self.response()
        data["usage"]["prompt_tokens"] = 4
        with self.assertRaises(ValueError):
            m.parse_completion(data, [1, 2, 3])

    def test_arm_setup_failure_retains_receipt_and_removes_credential(self):
        directory = self.path.parent/"failed-arm"
        cell, model = self.plan["cells"][0], self.plan["models"]["q"]
        with patch.object(m, "serve_command", side_effect=ValueError("setup refused")):
            with self.assertRaisesRegex(ValueError,"setup refused"):
                m.run_arm(cell, model, "compat", {}, {}, directory, 18080, 30, 10)
        record = json.loads((directory/"result.json").read_text())
        ipc = json.loads((directory/"ipc.json").read_text())
        self.addCleanup(shutil.rmtree, ipc["path"], True)
        self.assertEqual(record["status"],"failed")
        self.assertEqual(record["teardown"],"not-started")
        self.assertEqual(record["server_log"]["status"],"not-created")
        self.assertFalse((directory/"api-key").exists())
        self.assertIn("setup refused",record["error"])

    def test_tokenization_uses_isolated_sdk_child_and_validates_ids(self):
        directory = self.path.parent / "tokenizer"
        def worker(argv, *, env, directory, log, timeout):
            self.assertEqual(argv[:3],[sys.executable,"-I","-c"])
            self.assertIn("trust_remote_code=False",argv[3])
            self.assertEqual(env["LD_LIBRARY_PATH"],"/prepared-sdk")
            self.assertEqual(env["HF_HUB_OFFLINE"],"1")
            self.assertEqual(json.loads(Path(argv[4]).read_text())["corpus"],{"short":"text"})
            Path(argv[5]).write_text('{"short":[1,2,3]}')
            return 0
        with patch.object(m,"run_qualified_worker",side_effect=worker):
            self.assertEqual(m.tokenize_corpus("/local/model",{"short":"text"},
                {"LD_LIBRARY_PATH":"/prepared-sdk"},directory),{"short":[1,2,3]})

    def test_failed_startup_keeps_raw_log_and_primary_error(self):
        directory = self.path.parent/"failed-server"
        cell, model = self.plan["cells"][0], self.plan["models"]["q"]
        fake = "print('startup fixture traceback'); raise SystemExit(7)"
        real_popen = m.subprocess.Popen
        def spawn(argv, **kwargs):
            return real_popen([sys.executable,"-I","-c",fake],**kwargs)
        def ready(proc, port, key, deadline):
            proc.wait(timeout=5)
            # Exercise the real exited-before-ready check without contacting
            # any actual listener, even if the test machine has one.
            original_wait_ready(proc,port,key,deadline)
        original_wait_ready = m.wait_ready
        with patch.object(m,"serve_command",return_value=["fixture"]), \
                patch.object(m,"require_idle"), patch.object(m,"port_available"), \
                patch.object(m,"wait_ready",side_effect=ready), \
                patch.object(m.subprocess,"Popen",side_effect=spawn):
            with self.assertRaises(m.StartupExit):
                m.run_arm(cell,model,"compat",{},dict(os.environ),directory,18080,30,10)
        record = json.loads((directory/"result.json").read_text())
        ipc = json.loads((directory/"ipc.json").read_text())
        self.addCleanup(shutil.rmtree,ipc["path"],True)
        self.assertEqual(record["startup_exit_code"],7)
        self.assertEqual(record["teardown"],"passed")
        self.assertEqual(record["status"],"failed")
        self.assertIn("startup fixture traceback",(directory/"server.log").read_text())
        self.assertEqual(record["server_log"]["sha256"],m.digest(directory/"server.log"))
        self.assertFalse((directory/"api-key").exists())

    def test_managed_graph_command_preserves_security_and_tuning(self):
        cell, model = self.plan["cells"][0], dict(self.plan["models"]["q"])
        root = self.path.parent / "local-model"
        root.mkdir()
        (root / "config.json").write_text("{}")
        model["path"] = str(root)
        args = m.launcher_args(cell, model, self.path.parent, 18080)
        key = self.path.parent / "api-key"
        key.write_text("a"*48)
        key.chmod(0o600)
        env = dict(m.ARMS["active"])
        argv = m.serve_command(m.deploy_parser().parse_args(args), env)
        self.assertIn("--disable-custom-all-reduce", argv)
        self.assertIn("--compilation-config", argv)
        self.assertIn("FULL_DECODE_ONLY", argv[argv.index("--compilation-config")+1])
        self.assertIn("gptq", argv)
        self.assertIn("127.0.0.1", argv)
        self.assertNotIn("--trust-remote-code", argv)
        self.assertNotIn("a"*48, argv)
        self.assertEqual(env["VLLM_API_KEY"], "a"*48)
        self.assertEqual(env["VLLM_ALLOW_INSECURE_SERIALIZATION"], "0")


if __name__ == "__main__":
    unittest.main()
