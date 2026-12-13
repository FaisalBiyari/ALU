# SPDX-License-Identifier: GPL-3.0-only
"""F-15: build identity and real builder dispatch, without GPU or host builds."""
from contextlib import ExitStack, redirect_stdout, redirect_stderr
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_vllm_host as builder
import lds_host
import rocm_host

COMMIT = lds_host.HOST_COMMIT
VERSION = "0.34.0+g62d4bc3c7.rocm100"


def stack():
    return dict(torch_version="2.13.0+rocm10.0.0",
                torch_distribution_version="2.13.0+rocm10.0.0",
                triton_version="3.8.0+git669b31ac.rocm10.0.0",
                triton_distribution_version="3.8.0+git669b31ac.rocm10.0.0",
                hip_version="7.15.26333", cuda_version=None,
                rocm_core_versions={"devel": "10.0.0", "core": "10.0.0"})


class HostVersionPolicyTests(unittest.TestCase):
    def test_exact_scoped_version_and_receipt(self):
        env = {"VLLM_TARGET_DEVICE": "rocm", "HSA_OVERRIDE_GFX_VERSION": "10.3.0",
               "ROCM_HOME": "/sdk", "MAX_JOBS": "8"}
        result, receipt = builder.variant_build_environment(env, COMMIT, stack())
        self.assertEqual(result, dict(env, VLLM_VERSION_OVERRIDE=VERSION))
        self.assertNotIn("VLLM_VERSION_OVERRIDE", env)
        self.assertNotIn("SETUPTOOLS_SCM_PRETEND_VERSION", result)
        self.assertEqual(receipt["expected_version"], VERSION)
        self.assertEqual(receipt["host_commit"], COMMIT)
        self.assertEqual(receipt["stack"], stack())
        self.assertEqual(receipt["target_device"], "rocm")

    def test_reject_inherited_source_or_version_overrides(self):
        for name, value in (
            ("VLLM_VERSION_OVERRIDE", VERSION),
            ("SETUPTOOLS_SCM_PRETEND_VERSION", VERSION),
            ("SETUPTOOLS_SCM_PRETEND_VERSION_FOR_VLLM", VERSION),
            ("SETUPTOOLS_SCM_OVERRIDES_FOR_VLLM", "{}"),
            ("VLLM_USE_PRECOMPILED", "1"),
            ("VLLM_USE_PRECOMPILED_RUST", "true"),
            ("VLLM_PRECOMPILED_WHEEL_LOCATION", "unreviewed.whl"),
            ("VLLM_PRECOMPILED_WHEEL_COMMIT", "a" * 40),
            ("VLLM_SKIP_VERSION_SUFFIX", "1"),
            ("VLLM_MAIN_CUDA_VERSION", "10.0.0"),
            ("CMAKE_ARGS", "-DFETCHCONTENT_SOURCE_DIR_AITER=/unreviewed"),
            ("FETCHCONTENT_BASE_DIR", "/unreviewed"),
            ("VLLM_ROCM_FLASH_ATTN_SRC_DIR", "/unreviewed"),
        ):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                builder.host_build_environment({name: value})

    def test_false_controls_removed_without_altering_sdk_controls(self):
        result = builder.host_build_environment({
            "VLLM_USE_PRECOMPILED": "0", "VLLM_SKIP_VERSION_SUFFIX": "false",
            "VLLM_VERSION_OVERRIDE": "", "SETUPTOOLS_SCM_PRETEND_VERSION": "",
            "PYTORCH_ROCM_ARCH": "gfx1030", "ALU_FORCE": "1",
            "HSA_OVERRIDE_GFX_VERSION": "10.3.0"})
        self.assertEqual(result, {"PYTORCH_ROCM_ARCH": "gfx1030", "ALU_FORCE": "1",
                                  "HSA_OVERRIDE_GFX_VERSION": "10.3.0"})

    def test_wrong_source_or_backend_refused(self):
        for env, commit in (({"VLLM_TARGET_DEVICE": "rocm"}, "a" * 40),
                            ({"VLLM_TARGET_DEVICE": "cuda"}, COMMIT), ({}, COMMIT)):
            with self.subTest(env=env, commit=commit), self.assertRaises(ValueError):
                builder.variant_build_environment(env, commit, stack())

    def test_unverified_or_mixed_stack_refused(self):
        for changes in (
            {"hip_version": None}, {"hip_version": ""},
            {"cuda_version": "13.0"},
            {"torch_distribution_version": "2.13.1+rocm10.0.0"},
            {"torch_version": "2.13.0+cpu", "torch_distribution_version": "2.13.0+cpu"},
            {"torch_version": "2.13.0+rocm10.1.0", "torch_distribution_version": "2.13.0+rocm10.1.0"},
            {"rocm_core_versions": {}}, {"rocm_core_versions": {"devel": "10.1.0"}},
            {"rocm_core_versions": {"devel": "10.0.0", "core": "10.1.0"}},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                builder.variant_build_environment({"VLLM_TARGET_DEVICE": "rocm"},
                                                  COMMIT, dict(stack(), **changes))

    def test_probe_uses_isolated_sdk_subprocess(self):
        env = {"VLLM_TARGET_DEVICE": "rocm", "ROCM_HOME": "/sdk"}
        with patch.object(builder.subprocess, "check_output", return_value=json.dumps(stack())) as call:
            self.assertEqual(builder.probe_variant_stack(env), stack())
        argv = call.call_args.args[0]
        self.assertEqual(argv[:3], [sys.executable, "-I", "-c"])
        self.assertIn("getROCmVersion", argv[3])
        self.assertEqual(call.call_args.kwargs, dict(env=env, cwd="/", text=True))


class HostBuilderDispatchTests(unittest.TestCase):
    def build(self, selector=None, version=VERSION, metadata_version=None,
              checked_version=None, inherited=None, locked=False):
        # Exercise main's actual checkout, dispatch, wheel parsing and receipt
        # paths. External Git, SDK, patch application and native compilation
        # are mocked, not claimed as physical qualification.
        with tempfile.TemporaryDirectory() as temp, ExitStack() as mocks:
            root = Path(temp)
            source, output, sdk = root / "source", root / "out", root / "sdk"
            source.mkdir()
            (sdk / "bin").mkdir(parents=True)
            (sdk / "bin/hipcc").touch()
            argv = ["build_vllm_host.py", "--source", str(source), "--commit", COMMIT,
                    "--output-dir", str(output)]
            if selector:
                argv.append(selector)
            lock_sha = None
            if locked:
                wheelhouse = root / "wheelhouse"
                wheelhouse.mkdir()
                lock = root / "lock"
                lock.write_text("torch==2.13.0+rocm10.0.0 --hash=sha256:" + "a"*64 + "\n")
                lock_sha = builder.digest(lock)
                argv += ["--wheelhouse",str(wheelhouse),"--lock",str(lock)]
            env = dict(ROCM_HOME=str(sdk), VLLM_TARGET_DEVICE="rocm", PATH="/usr/bin",
                       **(inherited or {}))
            variant = lds_host.VARIANT if selector in ("--lds-fp16", "--lds-bf16") else rocm_host.GUARD_VARIANT
            changed = {"fake.py": {"source_sha256": "a" * 64}}
            statuses = iter(("", " M fake.py"))
            builds, pip_envs = [], []

            def git(args, env, cwd="/"):
                if "rev-parse" in args:
                    return builder.HOST_TREE if "HEAD^{tree}" in args else COMMIT
                if args[0] == "status":
                    return next(statuses)
                return ""

            def run(args, env, cwd="/"):
                if "bdist_wheel" not in args:
                    return
                builds.append(dict(env))
                wheel = Path(args[-1]) / f"vllm-{version}-cp312-cp312-linux_x86_64.whl"
                with zipfile.ZipFile(wheel, "w") as archive:
                    archive.writestr("vllm.dist-info/METADATA",
                                     "Name: vllm\nVersion: " + (metadata_version or version) + "\n")

            mocks.enter_context(patch.object(sys, "argv", argv))
            mocks.enter_context(patch.object(builder, "check_target"))
            mocks.enter_context(patch.object(builder, "installed", return_value=None))
            mocks.enter_context(patch.object(builder, "clean_env", return_value=dict(inherited or {})))
            mocks.enter_context(patch.object(builder, "sdk_env", return_value=env))
            mocks.enter_context(patch.object(builder, "git", side_effect=git))
            mocks.enter_context(patch.object(builder, "run", side_effect=run))
            mocks.enter_context(patch.object(builder, "pip", side_effect=lambda a, e: pip_envs.append(dict(e))))
            probe = mocks.enter_context(patch.object(builder, "probe_variant_stack", return_value=stack()))
            mocks.enter_context(patch.object(rocm_host, "apply", return_value={
                "variant": variant, "host_commit": COMMIT, "modules": changed}))
            mocks.enter_context(patch.object(rocm_host, "modules", return_value=("fake.py",)))
            mocks.enter_context(patch.object(rocm_host, "verify_wheel", return_value={
                "variant": variant, "host_commit": COMMIT, "modules": changed,
                "host_version": checked_version or version}))
            mocks.enter_context(patch.object(rocm_host, "verify_stock_preimages", return_value={
                "variant":"pinned-stock-preimages","host_commit":COMMIT,"modules":changed,
                "host_version":checked_version or version}))
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as err:
                result = builder.main()
            receipts = [json.loads(path.read_text()) for path in output.glob("*.json")]
            return dict(result=result, builds=builds, pip_envs=pip_envs, receipts=receipts,
                        probe_calls=probe.call_count, wheels=len(list(output.glob("*.whl"))),
                        lock_sha=lock_sha, error=err.getvalue())

    def test_guard_and_both_lds_selectors_use_exact_build_only_override(self):
        for selector, dtype in (("--rocm-host-compat", None), ("--lds-fp16", "float16"),
                                ("--lds-bf16", "bfloat16")):
            with self.subTest(selector=selector):
                row = self.build(selector)
                self.assertEqual(row["result"], 0, row["error"])
                self.assertEqual(row["probe_calls"], 1)
                self.assertEqual(row["builds"][0]["VLLM_VERSION_OVERRIDE"], VERSION)
                self.assertTrue(all("VLLM_VERSION_OVERRIDE" not in e for e in row["pip_envs"]))
                self.assertEqual(row["wheels"], 1)
                receipt = row["receipts"][0]
                self.assertEqual(receipt["requested_dtype"], dtype)
                self.assertEqual(receipt["host_version"], VERSION)
                self.assertEqual(receipt["version_policy"]["expected_version"], VERSION)
                self.assertEqual(receipt["version_policy"]["stack"], stack())
                self.assertEqual(len(receipt["wheel_sha256"]), 64)

    def test_stock_keeps_upstream_version_path(self):
        row = self.build(version="0.34.0+rocm100")
        self.assertEqual(row["result"], 0, row["error"])
        self.assertEqual(row["probe_calls"], 0)
        self.assertNotIn("VLLM_VERSION_OVERRIDE", row["builds"][0])
        receipt = row["receipts"][0]
        self.assertEqual(receipt["variant"], "pinned-stock-preimages")
        self.assertIsNone(receipt["dependency_lock_sha256"])
        self.assertIsNone(receipt["version_policy"]["stack"])

    def test_locked_stock_receipt_uses_actual_lock_and_no_version_override(self):
        row = self.build(version="0.34.0+rocm100",locked=True)
        self.assertEqual(row["result"],0,row["error"])
        self.assertEqual(row["probe_calls"],1)
        self.assertNotIn("VLLM_VERSION_OVERRIDE",row["builds"][0])
        receipt=row["receipts"][0]
        self.assertEqual(receipt["source_tree"],builder.HOST_TREE)
        self.assertEqual(receipt["dependency_lock_sha256"],row["lock_sha"])
        self.assertEqual(receipt["builder_sha256"],builder.digest(builder.__file__))
        self.assertEqual(receipt["version_policy"]["method"],"upstream-scm-v1")
        self.assertEqual(receipt["version_policy"]["stack"],stack())

    def test_locked_stock_refuses_non_rocm100_version(self):
        row=self.build(version="0.34.0",locked=True)
        self.assertEqual(row["result"],1)
        self.assertEqual(row["wheels"],0)

    def test_dirty_development_or_incorrect_local_label_refused(self):
        for version in ("0.34.1.dev0+g62d4bc3c7.d20261208", "0.34.0+rocm100"):
            with self.subTest(version=version):
                row = self.build("--rocm-host-compat", version=version)
                self.assertEqual(row["result"], 1)
                self.assertEqual(row["wheels"], 0)

    def test_metadata_and_verifier_version_mismatch_refused(self):
        for kwargs in ({"metadata_version": "0.34.0"}, {"checked_version": "0.34.0"}):
            with self.subTest(kwargs=kwargs):
                row = self.build("--lds-fp16", **kwargs)
                self.assertEqual(row["result"], 1)
                self.assertEqual(row["wheels"], 0)

    def test_external_override_refuses_before_compilation_even_for_stock(self):
        for selector in (None, "--rocm-host-compat"):
            row = self.build(selector, inherited={"VLLM_VERSION_OVERRIDE": VERSION})
            self.assertEqual(row["result"], 1)
            self.assertEqual(row["builds"], [])
            self.assertEqual(row["probe_calls"], 0)


if __name__ == "__main__":
    unittest.main()
