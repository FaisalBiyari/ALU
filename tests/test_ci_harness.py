# SPDX-License-Identifier: GPL-3.0-only
"""CPU regressions for the strict CI harness and its failure policy."""
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_ci_tests as ci


class HarnessTests(unittest.TestCase):
    def result(self, function):
        class Sample(unittest.TestCase):
            def test_sample(self):
                function(self)
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(Sample)
        name = next(ci.flatten(suite)).id()
        result = unittest.TextTestRunner(stream=io.StringIO(), resultclass=ci.CountedResult).run(suite)
        return result, name

    def test_pass_and_failure(self):
        result, _ = self.result(lambda test: None)
        self.assertTrue(ci.summarize(result, set())["ok"])
        self.assertEqual(ci.summarize(result, set())["passed"], 1)
        result, _ = self.result(lambda test: test.fail("fixture"))
        self.assertFalse(ci.summarize(result, set())["ok"])
        self.assertEqual(ci.summarize(result, set())["passed"], 0)

    def test_unexpected_skip_fails(self):
        result, name = self.result(lambda test: test.skipTest("fixture"))
        self.assertFalse(ci.summarize(result, set())["ok"])
        self.assertEqual(ci.summarize(result, set())["unexpected_skips"], [name])
        self.assertTrue(ci.summarize(result, {name})["ok"])

    def test_missing_skip_fails(self):
        result, name = self.result(lambda test: None)
        self.assertFalse(ci.summarize(result, {name})["ok"])

    def test_empty_suite_fails(self):
        result = unittest.TextTestRunner(stream=io.StringIO(), resultclass=ci.CountedResult).run(unittest.TestSuite())
        self.assertFalse(ci.summarize(result, set())["ok"])

    def test_clean_cpu_environment(self):
        env = ci.cpu_environment({"ALU_TEST_NATIVE_GPU": "1", "ALU_FORCE": "1",
                                  "HSA_OVERRIDE_GFX_VERSION": "10.3.0", "ROCR_VISIBLE_DEVICES": "0",
                                  "PYTHONPATH": "/fixture", "LD_PRELOAD": "/fixture",
                                  "VLLM_PLUGINS": "fixture", "PATH": os.defpath})
        for name in ("ALU_TEST_NATIVE_GPU", "ALU_FORCE", "HSA_OVERRIDE_GFX_VERSION",
                     "PYTHONPATH", "LD_PRELOAD", "VLLM_PLUGINS"):
            self.assertNotIn(name, env)
        for mask in ("CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"):
            self.assertEqual(env[mask], "")
        self.assertEqual(env["PATH"], os.defpath)

    def test_timeout_is_failure(self):
        with self.assertRaises(subprocess.TimeoutExpired):
            ci.bounded_run([sys.executable, "-I", "-c", "import time; time.sleep(60)"],
                           ci.cpu_environment(), ROOT, 0.1)

    def test_exit_status_propagates(self):
        self.assertEqual(ci.bounded_run([sys.executable, "-I", "-c", "raise SystemExit(7)"],
                                        ci.cpu_environment(), ROOT, 5), 7)

    def test_source_only_allows_untracked_build_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            (root / ".gitignore").write_text("*.so\n*.whl\n")
            (root / "kernel.hip").write_text("// source\n")
            (root / "local.so").write_bytes(b"\x7fELFfixture")
            (root / "local.whl").write_bytes(b"wheel fixture")
            subprocess.run(["git", "add", ".gitignore", "kernel.hip"], cwd=root, check=True)
            self.assertEqual(ci.tracked_source_paths(root), [".gitignore", "kernel.hip"])

    def test_source_only_rejects_forced_tracked_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            (root / ".gitignore").write_text("*\n")
            for name, payload in (
                ("legacy.so", b"fixture"), ("versioned.so.7", b"fixture"),
                ("object.o", b"fixture"), ("wheel with spaces.whl", b"fixture"),
                ("device.hsaco", b"fixture"), ("renamed.dat", b"\x7fELFfixture"),
                ("archive.dat", b"!<arch>\n"), ("thin.dat", b"!<thin>\n"),
            ):
                with self.subTest(name=name):
                    (root / name).write_bytes(payload)
                    subprocess.run(["git", "add", "-f", "--", name], cwd=root, check=True)
                    with self.assertRaisesRegex(RuntimeError, "tracked compiled artifact"):
                        ci.tracked_source_paths(root)
                    subprocess.run(["git", "rm", "-f", "--", name], cwd=root,
                                   check=True, capture_output=True)

    def test_gpu_summary_requires_all_four_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = Path(tmp)/"result.json"
            data = {"run":4,"passed":4,"skipped":0,"failures":0,"errors":0,"ok":True}
            result.write_text(json.dumps(data))
            self.assertEqual(ci.validate_gpu_summary(result),data)
            for change in ({"run":3,"passed":3},{"skipped":1},{"ok":False},{"errors":1}):
                result.write_text(json.dumps(dict(data,**change)))
                with self.assertRaises(RuntimeError):
                    ci.validate_gpu_summary(result)

    def test_gpu_smoke_failure_retains_log_and_blocks_next_module(self):
        import qualification_runtime as runtime
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def fail(argv, *, env, directory, log, timeout):
                log.write_text("actual worker failure")
                return 7
            with patch.object(runtime, "run_qualified_worker", side_effect=fail) as worker:
                with self.assertRaisesRegex(RuntimeError, "exited 7"):
                    ci.run_gpu_modules({},root)
                self.assertEqual(worker.call_count,1)
            report = json.loads((root/"qualification.json").read_text())
            self.assertEqual(report["status"],"failed")
            names = sorted(ci.GPU_CLASSES)
            self.assertEqual(report["modules"][names[0]]["status"],"failed")
            self.assertEqual(report["modules"][names[1]]["status"],"not-tested")
            self.assertEqual((root/names[0]/"worker.log").read_text(),"actual worker failure")
            self.assertIn("sha256",report["modules"][names[0]]["log"])

    def test_missing_report_is_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ci.GPU_CLASSES:
                (root / (name + ".py")).touch()
            with patch.object(ci, "TESTS", root), patch.object(ci, "bounded_run", return_value=0), \
                    patch.dict(os.environ, {}, clear=True):
                self.assertEqual(ci.run_modules("cpu"), 1)


if __name__ == "__main__":
    unittest.main()
