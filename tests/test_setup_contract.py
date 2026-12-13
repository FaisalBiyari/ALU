# SPDX-License-Identifier: GPL-3.0-only
"""Exercise setup's configuration without importing torch or invoking a GPU compiler."""
import os
from pathlib import Path
import runpy
import shutil
import sys
import sysconfig
import tempfile
import types
import unittest
from unittest.mock import patch

from setuptools import Distribution, Extension
from setuptools.command.build_ext import build_ext

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import alu_build_manifest as manifest


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux engine build")
class SetupContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name) / "source"
        self.repo.mkdir()
        for filename in ("setup.py", "alu_build_manifest.py"):
            shutil.copyfile(ROOT / filename, self.repo / filename)
        paths = {p for sources in manifest.NATIVE_SOURCES.values() for p in sources}
        paths.update({"csrc/alu_compiler_policy.h", "wheel/alu_attn/__init__.py",
                      "wheel/alu_attn/w4a16/__init__.py", "wheel/alu_attn/quickreduce/__init__.py",
                      "README.md"})
        for rel in paths:
            target = self.repo / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("// fixture\n")
        shutil.copyfile(ROOT / "wheel/alu_attn/_version.py", self.repo / "wheel/alu_attn/_version.py")
        (self.repo / "alu_build_policy.py").write_text(
            "def validate_environment(): pass\n"
            "def harden_extension_args(flags, setup_file): return flags\n")
        sdk = Path(self.temp.name) / "sdk"
        (sdk / "bin").mkdir(parents=True)
        (sdk / "bin/hipcc").touch()
        torch = types.ModuleType("torch")
        torch.version = types.SimpleNamespace(hip="fixture")
        utils = types.ModuleType("torch.utils")
        cpp = types.ModuleType("torch.utils.cpp_extension")
        cpp.ROCM_HOME = str(sdk)
        cpp.CUDAExtension = Extension
        cpp.BuildExtension = build_ext
        self.modules = {"torch": torch, "torch.utils": utils, "torch.utils.cpp_extension": cpp}

    def invoke(self, arch="gfx1030"):
        cwd = Path.cwd()
        identity = manifest.native_identity(self.repo)
        (self.repo / manifest.IDENTITY_HEADER).write_text(manifest.identity_header(identity), encoding="ascii")
        try:
            with patch.dict(os.environ, {"PYTORCH_ROCM_ARCH": arch, "ALU_EXPECTED_BUILD_ID": identity}), \
                 patch.dict(sys.modules, self.modules), patch("setuptools.setup") as setup:
                runpy.run_path(str(self.repo / "setup.py"), run_name="__main__")
                return setup.call_args.kwargs
        finally:
            os.chdir(cwd)

    def test_setup_wires_all_modules_and_loader_names(self):
        result = self.invoke()
        extensions = result["ext_modules"]
        self.assertEqual({e.name for e in extensions}, set(manifest.NATIVE_SOURCES))
        self.assertEqual(set(result["packages"]), {"alu_attn", "alu_attn.w4a16", "alu_attn.quickreduce"})
        self.assertEqual(set(result["entry_points"]), {"vllm.general_plugins", "vllm.platform_plugins"})
        self.assertFalse(result["include_package_data"])
        self.assertEqual(result["version"], runpy.run_path(str(ROOT / "wheel/alu_attn/_version.py"))["__version__"])
        self.assertEqual(result["python_requires"], ">=3.12,<3.13")
        self.assertEqual(result["install_requires"], ["torch"])
        self.assertEqual(set(result["license_files"]), {
            "LICENSE", "NOTICE", "LICENSES/Apache-2.0.txt", "LICENSES/vLLM-Apache-2.0.txt",
            "LICENSES/flash-linear-attention-MIT.txt",
        })
        for ext in extensions:
            self.assertEqual(tuple(ext.sources), manifest.NATIVE_SOURCES[ext.name])
            self.assertIn("--offload-arch=gfx1030", ext.extra_compile_args["nvcc"])
            self.assertIn(manifest.COMMON_SOURCE, ext.sources)
            self.assertIn(str(self.repo / manifest.IDENTITY_HEADER), ext.extra_compile_args["cxx"])
            self.assertIn(manifest.IDENTITY_HEADER, ext.depends)
        command = result["cmdclass"]["build_ext"](Distribution({"ext_modules": extensions}))
        command.ensure_finalized()
        suffix = sysconfig.get_config_var("EXT_SUFFIX")
        for name in manifest.NATIVE_SOURCES:
            leaf = name.rsplit(".", 1)[-1]
            ext = ".so" if leaf in manifest.FIXED_NAMES else suffix
            self.assertEqual(command.get_ext_filename(name), name.replace(".", os.sep) + ext)
            self.assertEqual(command.get_ext_filename(leaf), leaf + ext)

    def test_rejects_prebuilt_source_tree(self):
        (self.repo / "wheel/alu_attn/stale.so").touch()
        with self.assertRaisesRegex(RuntimeError, "Prebuilt libraries"):
            self.invoke()

    def test_rejects_unsupported_build_architecture(self):
        with self.assertRaisesRegex(RuntimeError, "source-build target is gfx1030"):
            self.invoke("gfx90a")


if __name__ == "__main__":
    unittest.main()
