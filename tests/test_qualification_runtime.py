# SPDX-License-Identifier: GPL-3.0-only
"""CPU lifecycle and continuation regression tests; no ROCm dependency."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from qualification_runtime import (private_caches, recoverable_numerical_failure,
                                   require_idle, run_logged, save_json)


class QualificationRuntimeTests(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name)

    def test_only_finite_reported_mismatch_is_recoverable(self):
        report = self.root / "case.json"
        value = {"schema": 1, "case": "backward", "device": 2, "seed": 160034,
                 "status": "failed", "error": "AssertionError: dq", "checks": [],
                 "comparisons": [{"label": "dq", "passed": False, "outside_tolerance": 3,
                                  "dtype": "torch.float16", "expected_dtype": "torch.float16",
                                  "shape": [2, 3], "atol": .003, "rtol": .02,
                                  "max_abs": .02, "max_rel_floor_1e-12": 1.,
                                  "actual_nonfinite": 0, "reference_nonfinite": 0}]}
        save_json(report, value)
        self.assertTrue(recoverable_numerical_failure(report, "backward", 2, 1))
        for case, device, status in (("dense", 2, 1), ("backward", 1, 1), ("backward", 2, -9),
                                     ("backward", 2, 0)):
            self.assertFalse(recoverable_numerical_failure(report, case, device, status))
        for key, bad in (("actual_nonfinite", 1), ("reference_nonfinite", 1),
                         ("outside_tolerance", 0), ("outside_tolerance", 7),
                         ("dtype", "torch.float32"), ("shape", []),
                         ("max_abs", None), ("passed", True)):
            candidate = json.loads(json.dumps(value))
            candidate["comparisons"][0][key] = bad
            save_json(report, candidate)
            self.assertFalse(recoverable_numerical_failure(report, "backward", 2, 1))
        value["error"] = "RuntimeError: asynchronous HIP error"
        save_json(report, value)
        self.assertFalse(recoverable_numerical_failure(report, "backward", 2, 1))
        report.unlink()
        self.assertFalse(recoverable_numerical_failure(report, "backward", 2, 1))

    def test_idle_check_fails_closed(self):
        root = self.root / "kfd"
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            require_idle(root=root, timeout=0)
        root.mkdir()
        require_idle(root=root, timeout=0)
        (root / "123").mkdir()
        with self.assertRaisesRegex(RuntimeError, "clients remain"):
            require_idle(root=root, timeout=0)

    def test_private_caches_are_new_and_distinct(self):
        a, b = self.root / "a", self.root / "b"
        a.mkdir(); b.mkdir()
        x = private_caches({"PATH": "/bin"}, a)
        y = private_caches({"PATH": "/bin"}, b)
        self.assertEqual(x["PATH"], "/bin")
        for key in ("TMPDIR", "HF_HOME", "VLLM_CACHE_ROOT", "TRITON_CACHE_DIR"):
            self.assertNotEqual(x[key], y[key])
            self.assertTrue(Path(x[key]).is_dir())
        with self.assertRaises(FileExistsError):
            private_caches({}, a)

    def test_real_subprocess_success_failure_and_timeout(self):
        for rc in (0, 7):
            log = self.root / f"exit-{rc}.log"
            result = run_logged([sys.executable, "-c", f"print('child'); raise SystemExit({rc})"],
                                env=dict(os.environ), log=log, timeout=5)
            self.assertEqual(result, rc)
            self.assertIn("child", log.read_text())
        with self.assertRaises(subprocess.TimeoutExpired):
            run_logged([sys.executable, "-c", "import time; time.sleep(60)"],
                       env=dict(os.environ), log=self.root / "timeout.log", timeout=.1)


if __name__ == "__main__":
    unittest.main()
