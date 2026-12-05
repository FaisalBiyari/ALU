# SPDX-License-Identifier: GPL-3.0-only
"""Host ELF and identity checks using actual compiled C++ shared libraries."""
import hashlib
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import types
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import alu_build_manifest as manifest
import alu_native_contract as native

IDENTITY = "a" * 64
SUFFIX = ".cpython-312-x86_64-linux-gnu.so"


class NativeContractTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="alu-elf-tests-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def compile_fixture(self, leaf, *, identity=IDENTITY, initializer=None, flags=()):
        header = self.root / "identity.h"
        header.write_text(manifest.identity_header(identity), encoding="ascii")
        fixture = self.root / "fixture.cpp"
        fixture.write_text('extern "C" __attribute__((visibility("default"))) '
                           'void* PyInit_' + (initializer or leaf) + '() { return nullptr; }\n')
        target = self.root / (leaf + ".so")
        subprocess.run(["c++", "-std=c++20", "-shared", "-fPIC", "-fno-fast-math",
                        "-include", str(header), "-include", str(ROOT / "csrc/alu_compiler_policy.h"),
                        str(ROOT / manifest.COMMON_SOURCE), str(fixture), *flags,
                        "-o", str(target)], check=True, capture_output=True, text=True)
        return target

    def test_inventory_matches_all_ten_modules(self):
        self.assertEqual(set(native.BINDINGS), set(manifest.NATIVE_SOURCES))
        self.assertEqual({native.member_name(name, SUFFIX) for name in native.BINDINGS},
                         manifest.expected_native_members(SUFFIX))
        self.assertEqual(len(native.BINDINGS), 10)
        for sources in manifest.NATIVE_SOURCES.values():
            self.assertIn(manifest.COMMON_SOURCE, sources)

    def test_compiled_identity_and_elf(self):
        target = self.compile_fixture("fixture")
        record = native.inspect_elf(target, "fixture")
        self.assertEqual(record["sha256"], hashlib.sha256(target.read_bytes()).hexdigest())
        self.assertEqual(record["initializer"], "PyInit_fixture")
        self.assertEqual(native.check_identity(target, IDENTITY),
                         f"{IDENTITY}:{native.COMPILER_POLICY}:cxx20")
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            native.check_identity(target, "b" * 64)

    def test_wrong_initializer(self):
        target = self.compile_fixture("fixture", initializer="other")
        with self.assertRaisesRegex(ValueError, "initializer"):
            native.inspect_elf(target, "fixture")

    def test_unsafe_rpath(self):
        target = self.compile_fixture("fixture", flags=("-Wl,-rpath,/tmp/unsafe",))
        with self.assertRaisesRegex(ValueError, "loader search path"):
            native.inspect_elf(target, "fixture")

    def test_origin_rpath(self):
        target = self.compile_fixture("fixture", flags=("-Wl,-rpath,$ORIGIN/lib",))
        self.assertEqual(native.inspect_elf(target, "fixture")["rpath"], ["$ORIGIN/lib"])

    def test_truncated_and_wrong_machine(self):
        with self.assertRaises(ValueError):
            native.elf_header(b"\x7fELFfixture")
        target = self.compile_fixture("fixture")
        raw = bytearray(target.read_bytes())
        struct.pack_into("<H", raw, 18, 183)
        with self.assertRaisesRegex(ValueError, "x86-64"):
            native.elf_header(raw[:64])
        target.write_bytes(raw[:64])
        struct.pack_into("<H", raw, 18, 62)
        target.write_bytes(raw[:64])
        with self.assertRaisesRegex(ValueError, "truncated"):
            native.inspect_elf(target, "fixture")

    def test_abi_marker_and_callable(self):
        for name, (markers, functions) in native.BINDINGS.items():
            attrs = {**markers, **{f: lambda: None for f in functions}}
            if name == "alu_attn._C":
                attrs.update(COMPILER_POLICY_ID=native.COMPILER_POLICY, CXX_STANDARD=20)
            mod = types.SimpleNamespace(**attrs)
            native.check_binding(mod, name, IDENTITY)
            delattr(mod, functions[0])
            with self.assertRaisesRegex(ValueError, "missing callable"):
                native.check_binding(mod, name, IDENTITY)
            if markers:
                marker = next(iter(markers))
                setattr(mod, marker, True)
                with self.assertRaisesRegex(ValueError, "incorrect or missing"):
                    native.check_binding(mod, name, IDENTITY)

    def test_native_source_identity_tracks_native_inputs(self):
        paths = set(manifest.native_inputs(ROOT)) | {"setup.py", "alu_build_manifest.py", "alu_build_policy.py"}
        for name in paths:
            target = self.root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, target)
        original = manifest.native_identity(ROOT)
        self.assertEqual(manifest.native_identity(self.root), original)
        (self.root / "README.md").write_text("not a native input")
        self.assertEqual(manifest.native_identity(self.root), original)
        path = self.root / manifest.COMMON_SOURCE
        path.write_bytes(path.read_bytes() + b"\n// changed\n")
        self.assertNotEqual(manifest.native_identity(self.root), original)


if __name__ == "__main__":
    unittest.main()
