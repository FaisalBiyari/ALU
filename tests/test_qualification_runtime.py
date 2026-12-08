# SPDX-License-Identifier: GPL-3.0-only
"""CPU lifecycle and continuation regression tests; no ROCm dependency."""
import hashlib
import json
import os
from pathlib import Path
import socket
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from qualification_runtime import (private_caches, recoverable_numerical_failure,
                                   require_idle, run_logged, save_json, short_ipc,
                                   port_available, log_evidence, run_qualified_worker)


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

    def test_long_evidence_path_uses_real_short_private_ipc(self):
        directory = self.root / ("deep-" + "x"*100) / ("nested-" + "y"*100)
        directory.mkdir(parents=True)
        with short_ipc({"TMPDIR": str(directory), "VLLM_RPC_BASE_PATH": "/wrong"}, directory) as env:
            root = Path(env["TMPDIR"])
            self.assertEqual(root, Path(env["VLLM_RPC_BASE_PATH"]))
            self.assertEqual(root.resolve(), root)
            self.assertFalse(root.is_relative_to(directory))
            self.assertEqual(root.stat().st_mode & 0o777, 0o700)
            self.assertLessEqual(len(os.fsencode(root)) + 37, 107)
            # A real AF_UNIX bind with the upstream UUID-length suffix.
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                endpoint = root / ("a"*36)
                sock.bind(str(endpoint))
                endpoint.unlink()
        self.assertFalse(root.exists())
        self.assertEqual(json.loads((directory/"ipc.json").read_text())["status"],
                         "removed-empty-after-clean-exit")

    def test_ipc_failure_preserves_scratch_and_evidence(self):
        with self.assertRaisesRegex(RuntimeError, "fixture"):
            with short_ipc({}, self.root) as env:
                root = Path(env["TMPDIR"])
                self.addCleanup(shutil.rmtree, root, True)
                (root/"diagnostic").write_text("keep")
                raise RuntimeError("fixture")
        self.assertEqual((root/"diagnostic").read_text(), "keep")
        self.assertIn("retained-on-failure", (self.root/"ipc.json").read_text())
        with self.assertRaises(FileExistsError):
            with short_ipc({}, self.root):
                self.fail("must not overwrite existing evidence")

    def test_port_probe_reuses_time_wait_but_refuses_listener(self):
        with socket.socket() as server:
            server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server.bind(("127.0.0.1", 0))
            server.listen(1)
            port = server.getsockname()[1]
            with self.assertRaisesRegex(RuntimeError, "remains unavailable"):
                port_available(port, timeout=0)
            # Server actively closes the accepted connection (TIME_WAIT).
            with socket.create_connection(("127.0.0.1", port), timeout=2) as client:
                conn, _ = server.accept()
                conn.shutdown(socket.SHUT_WR)
                self.assertEqual(client.recv(1), b"")
                client.shutdown(socket.SHUT_WR)
                conn.settimeout(2)
                self.assertEqual(conn.recv(1), b"")
                conn.close()
        port_available(port, timeout=0)

    def test_retained_log_hash_and_unsealed_log(self):
        log = self.root/"server.log"
        self.assertEqual(log_evidence(log, sealed=True)["status"],"not-created")
        log.write_bytes(b"failed worker\n")
        self.assertEqual(log_evidence(log, sealed=True)["sha256"],
                         hashlib.sha256(log.read_bytes()).hexdigest())
        self.assertNotIn("sha256",log_evidence(log,sealed=False))

    def test_worker_failure_preserves_log_and_rechecks_idle(self):
        log = self.root/"worker.log"
        with patch("qualification_runtime.require_idle") as idle:
            rc = run_qualified_worker([sys.executable, "-I", "-c", "print('error'); raise SystemExit(7)"],
                                      env=dict(os.environ), directory=self.root, log=log, timeout=5)
            self.assertEqual(rc, 7)
            self.assertEqual(idle.call_count, 2)
        self.assertIn("error",log.read_text())
        receipt = json.loads((self.root/"ipc.json").read_text())
        self.addCleanup(shutil.rmtree, receipt["path"], True)
        self.assertEqual(receipt["worker_exit_code"], 7)
        self.assertEqual(receipt["idle_after"], "passed")
        self.assertIn("retained-on-failure", receipt["status"])
        self.assertEqual(receipt["log"]["sha256"], hashlib.sha256(log.read_bytes()).hexdigest())

    def test_worker_cleanup_failure_keeps_original_exit_and_log(self):
        log = self.root/"worker.log"
        with patch("qualification_runtime.require_idle", side_effect=[
                None, RuntimeError("GPU clients remain")]):
            with self.assertRaisesRegex(RuntimeError, "GPU clients remain"):
                run_qualified_worker([sys.executable, "-I", "-c", "print('worker'); raise SystemExit(7)"],
                                     env=dict(os.environ), directory=self.root, log=log, timeout=5)
        receipt = json.loads((self.root/"ipc.json").read_text())
        self.addCleanup(shutil.rmtree, receipt["path"], True)
        self.assertEqual(receipt["worker_exit_code"],7)
        self.assertEqual(receipt["idle_after"],"failed")
        self.assertIn("GPU clients remain",receipt["idle_error"])
        self.assertEqual(receipt["log"]["status"],"retained-unsealed")
        self.assertIn("worker",log.read_text())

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
