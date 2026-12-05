# SPDX-License-Identifier: GPL-3.0-only
"""CPU-only tests of the source inventory and clean wheel build staging."""
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import alu_build_manifest as manifest


class BuildManifestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "repo"
        paths = set(manifest.SUPPORT_FILES) | {p for group in manifest.NATIVE_SOURCES.values() for p in group}
        paths.update({"csrc/alu_compiler_policy.h", "wheel/alu_attn/__init__.py"})
        for rel in paths:
            self.write(rel, "// fixture\n")

    def write(self, rel, content):
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        return path

    def test_ten_native_members(self):
        expected = manifest.expected_native_members(".cpython-312-x86_64-linux-gnu.so")
        self.assertEqual(len(expected), 10)
        self.assertIn("alu_attn/quickreduce/qr_gfx1030_vllm034.so", expected)
        self.assertIn("alu_attn/w4a16/alu_w4a16_ext.so", expected)
        self.assertIn("alu_attn/_C.cpython-312-x86_64-linux-gnu.so", expected)

    def test_stage_only_sources_and_transitive_includes(self):
        self.write("alu_midsm_ext.hip", '#include "alu_midsm.hip"\n')
        self.write("alu_midsm.hip", '#include "kernels/fixture.hpp"\n')
        self.write("kernels/fixture.hpp", "// fixture\n")
        self.write("wheel/alu_attn/old.so", "stale")
        self.write("build/old.so", "stale")
        staged = self.root.parent / "stage"
        manifest.stage_engine(self.root, staged)
        self.assertTrue((staged / "kernels/fixture.hpp").is_file())
        self.assertFalse(list(staged.rglob("*.so")))
        self.assertFalse((staged / "build").exists())
        with self.assertRaises(RuntimeError):
            manifest.stage_engine(self.root, staged)

    def test_missing_include_rejected(self):
        self.write("alu_midsm_ext.hip", '#include "missing.hip"\n')
        with self.assertRaises(RuntimeError):
            manifest.native_inputs(self.root)

    def test_out_of_tree_include_rejected(self):
        (self.root.parent / "outside.hpp").write_text("// fixture\n")
        self.write("alu_midsm_ext.hip", '#include "../outside.hpp"\n')
        with self.assertRaises(RuntimeError):
            manifest.native_inputs(self.root)

    def test_missing_source_rejected(self):
        (self.root / "alu_gemv.hip").unlink()
        with self.assertRaises(RuntimeError):
            manifest.native_inputs(self.root)

    def test_wheel_inventory(self):
        suffix = ".cpython-312-x86_64-linux-gnu.so"
        expected = manifest.expected_native_members(suffix)
        path = self.root.parent / "fixture.whl"
        with zipfile.ZipFile(path, "w") as archive:
            for name in expected:
                archive.writestr(name, b"\x7fELFfixture")
        self.assertEqual(manifest.verify_native_members(path, suffix), expected)
        with zipfile.ZipFile(path, "a") as archive:
            archive.writestr("alu_attn/stale.so", b"\x7fELFfixture")
        with self.assertRaises(RuntimeError):
            manifest.verify_native_members(path, suffix)

    def test_missing_or_invalid_wheel_member(self):
        suffix = ".cpython-312-x86_64-linux-gnu.so"
        expected = sorted(manifest.expected_native_members(suffix))
        path = self.root.parent / "fixture.whl"
        with zipfile.ZipFile(path, "w") as archive:
            for name in expected[:-1]:
                archive.writestr(name, b"\x7fELFfixture")
        with self.assertRaises(RuntimeError):
            manifest.verify_native_members(path, suffix)
        with zipfile.ZipFile(path, "a") as archive:
            archive.writestr(expected[-1], b"not ELF")
        with self.assertRaises(RuntimeError):
            manifest.verify_native_members(path, suffix)


if __name__ == "__main__":
    unittest.main()
