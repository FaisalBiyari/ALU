# SPDX-License-Identifier: GPL-3.0-only
"""CPU tests for the strict GPU qualification orchestration; never load ROCm."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_gpu_qualification as runner


class QualificationRunnerTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.report = Path(temporary.name) / "result.json"

    def write(self, data):
        self.report.write_text(json.dumps(data), encoding="utf-8")

    def example(self):
        return {"schema": 1, "case": "dense", "device": 0, "seed": 160034,
                "status": "passed", "comparisons": [{
                    "label": "out", "passed": True, "shape": [2, 3],
                    "dtype": "torch.float16", "expected_dtype": "torch.float16",
                    "atol": .002, "rtol": .01, "max_abs": .0001,
                    "max_rel_floor_1e-12": .001, "actual_nonfinite": 0,
                    "reference_nonfinite": 0, "outside_tolerance": 0}],
                "checks": [{"label": "contract", "passed": True}]}

    def test_worker_env_preserves_masks_scrubs_force_and_credentials(self):
        result = runner.worker_environment({
            "PATH": "/bin", "ROCR_VISIBLE_DEVICES": "2,0",
            "ALU_FORCE": "1", "ALU_DISABLE": "1", "ALU_W4A16_EXT": "/other.so",
            "ALU_QR_SERIALIZED_GRAPH": "1", "ALU_QR_ALLOW_PCIE": "1", "HF_TOKEN": "fixture",
            "VLLM_API_KEY": "fixture", "LD_PRELOAD": "/other.so",
            "PYTHONPATH": "/other", "NCCL_DEBUG": "INFO",
            "ALU_ALLOW_BF16_FP16_ATTENTION": "1", "ALU_ALLOW_FP16_LOGITS": "1",
            "ALU_EXPERIMENTAL_FP16_BATCH_BACKWARD": "1", "ALU_QR_QUALIFICATION_EVIDENCE": "1",
            "ROCM_HOME": "/sdk",
        }, allow_override=False)
        self.assertEqual(result["ROCR_VISIBLE_DEVICES"], "2,0")
        self.assertEqual(result["ROCM_HOME"], "/sdk")
        self.assertEqual(result["ALU_ALLOW_BF16_FP16_ATTENTION"], "0")
        self.assertEqual(result["ALU_ALLOW_FP16_LOGITS"], "0")
        self.assertEqual(result["ALU_EXPERIMENTAL_FP16_BATCH_BACKWARD"], "0")
        self.assertNotIn("ALU_QR_QUALIFICATION_EVIDENCE", result)
        for name in ("ALU_FORCE", "ALU_DISABLE", "ALU_W4A16_EXT", "ALU_QR_SERIALIZED_GRAPH",
                     "ALU_QR_ALLOW_PCIE", "HF_TOKEN", "VLLM_API_KEY", "LD_PRELOAD", "PYTHONPATH", "NCCL_DEBUG"):
            self.assertNotIn(name, result)

    def test_validated_isolation_marker_is_propagated(self):
        self.assertNotIn("ALU_CI_ISOLATED_RUNNER", runner.worker_environment({}, allow_override=False))
        for value in ("0", "yes"):
            self.assertNotIn("ALU_CI_ISOLATED_RUNNER", runner.worker_environment(
                {"ALU_CI_ISOLATED_RUNNER": value}, allow_override=False))
        self.assertEqual(runner.worker_environment({"ALU_CI_ISOLATED_RUNNER": "1",
            "ALU_FORCE": "1"}, allow_override=False)["ALU_CI_ISOLATED_RUNNER"], "1")

    def test_override_explicit_and_target_limited(self):
        source = {"HSA_OVERRIDE_GFX_VERSION": "10.3.0", "HSA_OVERRIDE_GFX_VERSION_1": "10.3.0"}
        with self.assertRaisesRegex(ValueError, "explicit"):
            runner.worker_environment(source, allow_override=False)
        env = runner.worker_environment(source, allow_override=True)
        for name, value in source.items():
            self.assertEqual(env[name], value)
        for invalid in ("9.0.0", "11.0.0", "10.3.1"):
            with self.assertRaisesRegex(ValueError, "only gfx1030"):
                runner.worker_environment({"HSA_OVERRIDE_GFX_VERSION_1": invalid}, allow_override=True)

    def test_case_inventory_matches_real_worker(self):
        self.assertEqual(runner.read_cases(ROOT / "tests/gpu_correctness.py"), runner.CASES)
        self.report.write_text('CASES = ("dense",)\n')
        with self.assertRaisesRegex(ValueError, "inventory differs"):
            runner.read_cases(self.report)

    def test_evidence_validates_complete_finite_metrics(self):
        self.write(self.example())
        self.assertEqual(runner.validate_evidence(self.report, "dense", 0),
                         {"comparisons": 1, "checks": 1})

    def test_evidence_rejects_missing_failed_or_wrong_worker(self):
        with self.assertRaises(FileNotFoundError):
            runner.validate_evidence(self.report, "dense", 0)
        for key, bad in (("status", "running"), ("case", "paged"), ("device", True),
                         ("device", 1), ("seed", 0), ("comparisons", [])):
            with self.subTest(key=key, value=bad):
                data = self.example()
                data[key] = bad
                self.write(data)
                with self.assertRaises(ValueError):
                    runner.validate_evidence(self.report, "dense", 0)

    def test_evidence_rejects_bad_numerical_metrics(self):
        for key, bad in (("passed", False), ("dtype", "torch.float32"),
                         ("max_abs", float("nan")), ("max_abs", float("inf")),
                         ("max_rel_floor_1e-12", None), ("rtol", -1),
                         ("shape", [0, 3]), ("outside_tolerance", 1),
                         ("actual_nonfinite", 1), ("reference_nonfinite", 1),
                         ("actual_nonfinite", False)):
            with self.subTest(key=key, value=bad):
                data = self.example()
                data["comparisons"][0][key] = bad
                self.write(data)
                with self.assertRaises(ValueError):
                    runner.validate_evidence(self.report, "dense", 0)

    def test_evidence_rejects_duplicate_and_failed_checks(self):
        for check in ({"label": "out", "passed": True},
                      {"label": "contract", "passed": False},
                      {"label": "", "passed": True}):
            with self.subTest(check=check):
                data = self.example()
                data["checks"] = [check]
                self.write(data)
                with self.assertRaises(ValueError):
                    runner.validate_evidence(self.report, "dense", 0)

    def test_qr_receipts_require_rank_routes_and_actual_inventory(self):
        unit = 2.0 ** -11
        data = {"schema": 1, "status": "passed", "world": 2, "seed": 160034,
                "rounding_unit": unit, "forward_error_gamma": unit/(1-unit),
                "rank_receipts": [{"rank": rank, "visible_ordinal": 1-rank,
                    "pci_identity": f"0000:0{rank+1}:00.0",
                    "route": "experimental-peer", "peer_probe_rounds": 4, "graph_probe_rounds": 4,
                    "exact_cases": 24, "fractional_cases": 6, "graph_checks": 10,
                    "disable_rejected": True, "mixed_policy_rejected": True,
                    "default_route": "rejected"} for rank in range(2)],
                "fractional": [{"elements": n, "native_max_abs": .01,
                    "rccl_max_abs": .01, "native_rccl_max_abs": .01, "max_bound": .02}
                    for n in (8, 8200, 16384, 16392, 65544, 163840)],
                "latency_observations": [{"elements": n, "rank_samples_us": [[4., 6.], [5., 7.]]}
                    for n in (5120, 16384, 32768, 163840)]}
        self.write(data)
        self.assertEqual(runner.validate_qr_evidence(self.report, 2, True, True, True)["ranks"], 2)
        for key, invalid in (("peer_probe_rounds", 0), ("route", "host-clique"),
                             ("graph_probe_rounds", 0), ("pci_identity", "0000:02:00.0"),
                             ("graph_checks", 0), ("visible_ordinal", 0),
                             ("mixed_policy_rejected", False)):
            item = data["rank_receipts"][0]
            old = item[key]
            item[key] = invalid
            self.write(data)
            with self.assertRaises(ValueError):
                runner.validate_qr_evidence(self.report, 2, True, True, True)
            item[key] = old
        data["extended"] = True
        self.write(data)
        with self.assertRaises(ValueError):
            runner.validate_qr_evidence(self.report, 2, True, True, True, True)
        for item in data["rank_receipts"]:
            item.update(stress_checks=256, graph_stress_checks=128,
                        rollback_checks=["post-export","post-bind"], wrong_current_device_checked=True,
                        wrong_tensor_device_rejected=True, recovery_checked=True)
        self.write(data)
        self.assertEqual(runner.validate_qr_evidence(self.report, 2, True, True, True, True)["stress_checks"],256)
        with self.assertRaises(ValueError):
            runner.validate_qr_evidence(self.report, 2, True, True, True)
        data["extended"] = False
        data["fractional"][0]["native_max_abs"] = 1.
        self.write(data)
        with self.assertRaises(ValueError):
            runner.validate_qr_evidence(self.report, 2, True, True, True)

    def test_policy_probe_must_have_successful_checks(self):
        data = {"status": "passed",
                "checks": [{"label": f"check-{i}", "passed": True} for i in range(100)]}
        self.write(data)
        self.assertEqual(runner.validate_policy(self.report)["checks"], 100)
        data["checks"][0]["passed"] = False
        self.write(data)
        with self.assertRaises(ValueError):
            runner.validate_policy(self.report)
        data["checks"] = []
        self.write(data)
        with self.assertRaises(ValueError):
            runner.validate_policy(self.report)


if __name__ == "__main__":
    unittest.main()
