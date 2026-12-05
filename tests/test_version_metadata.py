# SPDX-License-Identifier: GPL-3.0-only
"""CPU-only regression tests for distribution versions and metadata."""
from email.parser import BytesParser
import importlib.util
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import tomllib
import types
import unittest
from unittest.mock import patch
import zipfile

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "wheel/alu_attn"
ADDON = ROOT / "addons/alu_qwen3827"
ENGINE_VERSION = runpy.run_path(str(ENGINE / "_version.py"))["__version__"]
ADDON_VERSION = runpy.run_path(str(ADDON / "_version.py"))["__version__"]


class VersionMetadataTests(unittest.TestCase):
    def test_development_dependency_pair(self):
        data = tomllib.loads((ADDON / "pyproject.toml").read_text())
        project = data["project"]
        self.assertTrue(Version(ENGINE_VERSION).is_prerelease)
        self.assertTrue(Version(ADDON_VERSION).is_prerelease)
        requirements = {r.name: r for r in map(Requirement, project["dependencies"])}
        self.assertEqual(str(requirements["alu-attn"].specifier), "==" + ENGINE_VERSION)
        self.assertEqual(project["requires-python"], ">=3.12,<3.13")
        self.assertEqual(data["tool"]["setuptools"]["dynamic"]["version"]["attr"],
                         "alu_qwen3827._version.__version__")

    def test_flash_alias_keeps_engine_version_and_exports(self):
        with patch.dict(sys.modules):
            spec = importlib.util.spec_from_file_location("alu_attn", ENGINE / "__init__.py")
            engine = importlib.util.module_from_spec(spec)
            sys.modules["alu_attn"] = engine
            names = ("flash_attn_interface", "fa3_interface", "paged", "bert_padding", "torch_op",
                     "layers", "layers.rotary", "modules", "modules.mha", "ops", "ops.triton",
                     "ops.triton.layer_norm", "ops.rms_norm", "ops.layer_norm")
            for name in names:
                fullname = "alu_attn." + name
                stub = types.ModuleType(fullname)
                sys.modules[fullname] = stub
                parent, child = fullname.rsplit(".", 1)
                setattr(sys.modules[parent], child, stub)
            fi = sys.modules["alu_attn.flash_attn_interface"]
            for name in ("flash_attn_func", "flash_attn_qkvpacked_func", "flash_attn_kvpacked_func",
                         "flash_attn_varlen_func", "flash_attn_varlen_qkvpacked_func",
                         "flash_attn_varlen_kvpacked_func", "flash_attn_combine", "flash_attn_with_kvcache"):
                setattr(fi, name, lambda: None)
            for name in ("paged_attention", "create_decode_workspace", "DecodeWorkspace"):
                setattr(engine.paged, name, object())
            engine.torch_op.register = lambda: None
            spec.loader.exec_module(engine)
            self.assertEqual(engine.__version__, ENGINE_VERSION)
            alias = engine.install_as_flash_attn()
            self.assertIsNot(alias, engine)
            self.assertEqual(engine.__version__, ENGINE_VERSION)
            self.assertEqual(alias.__version__, engine.FLASH_ATTN_API_VERSION)
            self.assertEqual(Version(alias.__version__).base_version, "2.8.3")
            self.assertIs(alias.flash_attn_func, engine.flash_attn_func)
            self.assertIs(sys.modules["flash_attn"], alias)
            self.assertIs(sys.modules["flash_attn.flash_attn_interface"], fi)
            self.assertIs(sys.modules["flash_attn_interface"], engine.fa3_interface)
            from flash_attn.layers import rotary
            self.assertIs(rotary, engine.layers.rotary)
            self.assertIs(engine.install_as_flash_attn(), alias)
            self.assertEqual(engine.__version__, ENGINE_VERSION)

    def test_addon_wheel_metadata_without_importing_plugin(self):
        # Build a metadata fixture with the real config and version module.
        # The raising __init__ verifies setuptools does not import GPU code.
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, output = root / "source", root / "out"
            source.mkdir()
            output.mkdir()
            for name in ("pyproject.toml", "_version.py", "LICENSE", "README.md"):
                shutil.copyfile(ADDON / name, source / name)
            (source / "__init__.py").write_text('raise RuntimeError("Package imported during build")\n')
            (source / "plugin.py").write_text('raise RuntimeError("Plugin imported during build")\n')
            result = subprocess.run([sys.executable, "-c",
                "from setuptools.build_meta import build_wheel; import sys; build_wheel(sys.argv[1])",
                str(output)], cwd=source, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            wheels = list(output.glob("*.whl"))
            self.assertEqual([w.name for w in wheels], [f"alu_qwen3827-{ADDON_VERSION}-py3-none-any.whl"])
            with zipfile.ZipFile(wheels[0]) as wheel:
                names = wheel.namelist()
                prefix = f"alu_qwen3827-{ADDON_VERSION}.dist-info/"
                metadata = BytesParser().parsebytes(wheel.read(prefix + "METADATA"))
                self.assertEqual(metadata["Version"], ADDON_VERSION)
                self.assertEqual(SpecifierSet(metadata["Requires-Python"]), SpecifierSet(">=3.12,<3.13"))
                self.assertEqual(metadata["License-Expression"], "GPL-3.0-only")
                self.assertIn(Requirement("alu-attn==" + ENGINE_VERSION),
                              list(map(Requirement, metadata.get_all("Requires-Dist"))))
                self.assertIn(prefix + "licenses/LICENSE", names)
                self.assertIn("alu_qwen3827/_version.py", names)
                self.assertIn(b"alu_qwen3827.plugin:register_addon_plugins", wheel.read(prefix + "entry_points.txt"))


if __name__ == "__main__":
    unittest.main()
