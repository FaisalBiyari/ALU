# SPDX-License-Identifier: GPL-3.0-only
"""CPU-only archive and early-import checks; synthetic ELF files are not runnable."""
import base64
import csv
import hashlib
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from alu_build_manifest import expected_native_members
from alu_wheel_contract import ENTRY_POINTS, ENGINE_SUFFIX, package_info, verify_wheel


class WheelContractTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "repo"
        self.root.mkdir()
        self.engine = "0.14.0a1"
        self.addon = "0.10.0a1"
        for rel in ("LICENSE", "NOTICE", "LICENSES/Apache-2.0.txt", "LICENSES/vLLM-Apache-2.0.txt", "LICENSES/flash-linear-attention-MIT.txt", "addons/alu_qwen3827/LICENSE"):
            self.write(rel, "fixture license\n")
        for path, version in (("wheel/alu_attn", self.engine), ("addons/alu_qwen3827", self.addon)):
            self.write(path + "/__init__.py", "from ._version import __version__\n")
            self.write(path + "/_version.py", f'__version__ = "{version}"\n')
        for kind in ENTRY_POINTS:
            prefix = "wheel/" if kind == "engine" else "addons/"
            for group in ENTRY_POINTS[kind].values():
                for target in group.values():
                    mod, func = target.split(":")
                    self.write(prefix + mod.replace(".", "/") + ".py", f"def {func}():\n    pass\n")

    def write(self, name, text):
        file = self.root / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text)

    def payload(self, kind):
        package, source, sources, licenses, tag = package_info(self.root, kind)
        version = self.engine if kind == "engine" else self.addon
        prefix = f"{package}-{version}.dist-info/"
        entries = {name: path.read_bytes() for name, path in sources.items()}
        entries.update({prefix + "licenses/" + name: path.read_bytes() for name, path in licenses.items()})
        if kind == "engine":
            entries.update({name: b"\x7fELFfixture" for name in expected_native_members(ENGINE_SUFFIX)})
        lines = ["Metadata-Version: 2.4", f"Name: {package}", f"Version: {version}",
                 "Requires-Python: >=3.12,<3.13", "Requires-Dist: torch", "License-Expression: GPL-3.0-only"]
        if kind == "addon":
            lines.append("Requires-Dist: alu-attn==" + self.engine)
        lines.extend("License-File: " + p for p in licenses)
        entries[prefix + "METADATA"] = ("\n".join(lines) + "\n\n").encode()
        pure = "false" if kind == "engine" else "true"
        entries[prefix + "WHEEL"] = f"Wheel-Version: 1.0\nRoot-Is-Purelib: {pure}\nTag: {tag}\n".encode()
        entries[prefix + "entry_points.txt"] = "\n".join(
            f"[{group}]\n" + "\n".join(f"{name} = {target}" for name, target in values.items())
            for group, values in ENTRY_POINTS[kind].items()).encode()
        return self.root.parent / f"{package}-{version}-{tag}.whl", prefix, entries

    def archive(self, path, prefix, entries, change_record=None):
        rec = prefix + "RECORD"
        rows = [[name, "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("="), str(len(data))]
                for name, data in entries.items()] + [[rec, "", ""]]
        if change_record:
            rows = change_record(rows)
        buf = io.StringIO(newline="")
        csv.writer(buf).writerows(rows)
        with zipfile.ZipFile(path, "w") as archive:
            for name, data in entries.items():
                archive.writestr(name, data)
            archive.writestr(rec, buf.getvalue())
        return path

    def test_valid_engine_and_addon(self):
        for kind in ("engine", "addon"):
            with self.subTest(kind=kind):
                path, prefix, entries = self.payload(kind)
                result = verify_wheel(self.archive(path, prefix, entries), self.root, kind)
                self.assertEqual(result["native_libraries"], 10 if kind == "engine" else 0)

    def test_pinned_fla_license_identity_and_wheel_requirement(self):
        raw = (ROOT / "LICENSES/flash-linear-attention-MIT.txt").read_bytes()
        blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\x00" + raw).hexdigest()
        self.assertEqual(blob, "559c4d95cdff5c448233984c1a43417b77cd97d6")
        path, prefix, entries = self.payload("engine")
        member = prefix + "licenses/LICENSES/flash-linear-attention-MIT.txt"
        del entries[member]
        with self.assertRaisesRegex(ValueError, "inventory mismatch"):
            verify_wheel(self.archive(path, prefix, entries), self.root, "engine")
        entries[member] = b"changed license"
        with self.assertRaisesRegex(ValueError, "Source/license drift"):
            verify_wheel(self.archive(path, prefix, entries), self.root, "engine")

    def test_pinned_vllm_license_identity_and_wheel_requirement(self):
        raw = (ROOT / "LICENSES/vLLM-Apache-2.0.txt").read_bytes()
        blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\x00" + raw).hexdigest()
        self.assertEqual(blob, "261eeb9e9f8b2b4b0d119366dda99c6fd7d35c64")
        path, prefix, entries = self.payload("engine")
        member = prefix + "licenses/LICENSES/vLLM-Apache-2.0.txt"
        del entries[member]
        with self.assertRaisesRegex(ValueError, "inventory mismatch"):
            verify_wheel(self.archive(path, prefix, entries), self.root, "engine")
        entries[member] = b"changed license"
        with self.assertRaisesRegex(ValueError, "Source/license drift"):
            verify_wheel(self.archive(path, prefix, entries), self.root, "engine")

    def test_missing_source_with_valid_record_rejected(self):
        path, prefix, entries = self.payload("engine")
        del entries["alu_attn/platform.py"]
        with self.assertRaisesRegex(ValueError, "inventory mismatch"):
            verify_wheel(self.archive(path, prefix, entries), self.root, "engine")

    def test_source_drift_with_valid_record_rejected(self):
        path, prefix, entries = self.payload("addon")
        entries["alu_qwen3827/plugin.py"] += b"# stale\n"
        with self.assertRaisesRegex(ValueError, "Source/license drift"):
            verify_wheel(self.archive(path, prefix, entries), self.root, "addon")

    def test_record_missing_duplicate_or_hashless_rejected(self):
        path, prefix, entries = self.payload("addon")
        for change in (lambda r: r[1:], lambda r: r + [r[0]], lambda r: [[r[0][0], "", ""]] + r[1:]):
            with self.subTest(change=change):
                with self.assertRaisesRegex(ValueError, "RECORD"):
                    verify_wheel(self.archive(path, prefix, entries, change), self.root, "addon")

    def test_wrong_plugin_target_rejected(self):
        path, prefix, entries = self.payload("engine")
        entries[prefix + "entry_points.txt"] = entries[prefix + "entry_points.txt"].replace(b"platform_qualname", b"missing")
        with self.assertRaisesRegex(ValueError, "Wrong entry points"):
            verify_wheel(self.archive(path, prefix, entries), self.root, "engine")

    def test_wrong_dependency_pair_rejected(self):
        path, prefix, entries = self.payload("addon")
        entries[prefix + "METADATA"] = entries[prefix + "METADATA"].replace(self.engine.encode(), b"0.13.3")
        with self.assertRaisesRegex(ValueError, "Wrong dependency metadata"):
            verify_wheel(self.archive(path, prefix, entries), self.root, "addon")

    def test_unexpected_binary_rejected(self):
        path, prefix, entries = self.payload("addon")
        entries["alu_qwen3827/stale.so"] = b"\x7fELF"
        with self.assertRaisesRegex(ValueError, "inventory mismatch"):
            verify_wheel(self.archive(path, prefix, entries), self.root, "addon")

    def test_unsafe_archive_path_rejected(self):
        path, prefix, entries = self.payload("addon")
        entries["../unexpected.py"] = b""
        with self.assertRaisesRegex(ValueError, "Unsafe ZIP"):
            verify_wheel(self.archive(path, prefix, entries), self.root, "addon")

    def test_real_setuptools_addon_metadata_fixture(self):
        # The config/version/license are real, GPU-dependent modules are stubs.
        source = self.root / "addons/alu_qwen3827"
        real = ROOT / "addons/alu_qwen3827"
        for name in ("pyproject.toml", "_version.py", "LICENSE", "README.md"):
            shutil.copyfile(real / name, source / name)
        shutil.copyfile(ROOT / "wheel/alu_attn/_version.py", self.root / "wheel/alu_attn/_version.py")
        (source / "__init__.py").write_text('raise RuntimeError("must not import at build time")\n')
        output = self.root.parent / "out"
        output.mkdir()
        proc = subprocess.run([sys.executable, "-c", "from setuptools.build_meta import build_wheel; import sys; build_wheel(sys.argv[1])", str(output)],
                              cwd=source, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        built = list(output.glob("*.whl"))
        self.assertEqual(len(built), 1)
        self.assertEqual(verify_wheel(built[0], self.root, "addon")["entry_points"], 1)


    def test_actual_addon_wheel_entry_point(self):
        # Exercise the real package, not a synthetic top-level function fixture.
        output = self.root.parent / "real-addon-wheel"
        result = subprocess.run([sys.executable, "-I", str(ROOT / "scripts/build_addon_wheel.py"),
                                 "--output-dir", str(output)], cwd=ROOT,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        wheels = list(output.glob("*.whl"))
        self.assertEqual(len(wheels), 1)
        self.assertEqual(verify_wheel(wheels[0], ROOT, "addon")["entry_points"], 1)
        installed = self.root.parent / "real-addon-installed"
        with zipfile.ZipFile(wheels[0]) as archive:
            archive.extractall(installed)
        code = r'''import importlib.abc
from importlib import metadata
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock, patch
import sys

installed, engine, mode = sys.argv[1:]
sys.path.insert(0, installed)
if mode == "engine-present":
    sys.path.insert(0, engine)

class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        root = fullname.split(".")[0]
        if root in {"torch", "vllm"} or fullname == "alu_attn._C":
            raise AssertionError("Premature GPU or host import: " + fullname)
        if mode == "engine-missing" and root == "alu_attn":
            raise ModuleNotFoundError(fullname)

sys.meta_path.insert(0, Block())
dist, = metadata.distributions(path=[installed])
entry, = dist.entry_points
assert entry.value == "alu_qwen3827.plugin:register_addon_plugins"
register = entry.load()
from alu_qwen3827 import plugin, policy
assert register is plugin.register_addon_plugins
assert plugin.register_plugins is register
if mode == "engine-present":
    resolve = Mock(return_value={"base_on": False})
    report = Mock()
    with patch.object(policy, "resolve_addon_capability", resolve), patch.object(policy, "report_addon_capability", report):
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda _: register(), range(32)))
        plugin.register_plugins()
    resolve.assert_called_once_with()
    report.assert_called_once_with({"base_on": False})
else:
    assert not policy.resolve_addon_capability()["base_on"]
    register()
assert "torch" not in sys.modules
assert "vllm" not in sys.modules
'''
        for mode in ("engine-present", "engine-missing"):
            with self.subTest(mode=mode):
                result = subprocess.run([sys.executable, "-I", "-c", code, str(installed),
                                         str(ROOT / "wheel"), mode], cwd=ROOT,
                                        capture_output=True, text=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_installed_metadata_discovery(self):
        installed = self.root.parent / "installed"
        installed.mkdir()
        for kind in ENTRY_POINTS:
            path, prefix, entries = self.payload(kind)
            self.archive(path, prefix, entries)
            with zipfile.ZipFile(path) as archive:
                archive.extractall(installed)
        code = (
            "import sys; from pathlib import Path; "
            "from scripts.check_installed_plugins import check; "
            "assert len(check(Path(sys.argv[1]))) == 3"
        )
        env = {**os.environ, "PYTHONPATH": str(installed)}
        proc = subprocess.run([sys.executable, "-c", code, str(self.root)], cwd=ROOT,
                              env=env, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        # Duplicate global plugin names must not be silently selected.
        conflict = installed / "fixture_conflict-1.dist-info"
        conflict.mkdir()
        (conflict / "METADATA").write_text("Name: fixture-conflict\nVersion: 1\n")
        (conflict / "entry_points.txt").write_text("[vllm.platform_plugins]\nalu_attn = other:register\n")
        proc = subprocess.run([sys.executable, "-c", code, str(self.root)], cwd=ROOT,
                              env=env, capture_output=True, text=True)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("ambiguous entry point", proc.stderr)


class EarlyImportTests(unittest.TestCase):
    def test_engine_package_import_does_not_load_torch_or_vllm(self):
        code = '''import importlib.abc, sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'vllm'} or fullname == 'alu_attn._C':
            raise AssertionError('Premature import: ' + fullname)
sys.meta_path.insert(0, Block())
import alu_attn
assert alu_attn.__version__
assert callable(alu_attn.register_torch_op)
assert 'alu_attn.flash_attn_interface' not in sys.modules
'''
        env = {**os.environ, "PYTHONPATH": str(ROOT / "wheel")}
        proc = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)


if __name__ == "__main__":
    unittest.main()
