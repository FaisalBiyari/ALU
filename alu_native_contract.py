# SPDX-License-Identifier: GPL-3.0-only
"""Native ELF and installed ABI contracts for freshly built development wheels."""
import base64
import ctypes
import hashlib
from importlib import import_module, metadata, util
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import sysconfig
import tempfile
import zipfile

from alu_build_manifest import FIXED_NAMES, NATIVE_SOURCES, expected_native_members

NATIVE_BUILD_ABI = 1
COMPILER_POLICY = "alu-linux-cxx20-precise-v2"
# These are public/loader-facing binding names, not inferred from a stale .so.
BINDINGS = {
    "alu_attn._C": (
        {"ATTENTION_INTEGRATION_ABI": 1, "ATTENTION_BACKWARD_ABI": 1, "ATTENTION_BF16_POLICY_ABI": 1,
          "GDN_SLOT_VALIDATION_ABI": 1,
         "GDN_DECAY_DTYPE_ABI": 1, "DECODE_ABI_VERSION": 3},
        ("fwd", "bwd", "fwd_varlen", "dec", "gdn_prefill", "gdn_dec",
         "gdn_dec_fused", "gdn_dec_v4", "gdn_validate_slots")),
    "alu_attn.fusednorm_ext": ({"NORM_VALIDATION_ABI": 1}, ("fused_add_rmsnorm", "rmsnorm")),
    "alu_attn.gdn_decode_ext": (
        {"GDN_LEGACY_PRECISION_ABI": 1, "GDN_SLOT_VALIDATION_ABI": 1}, ("gdn_decode_fused",)),
    "alu_attn.gdn_fwd_h_ext": ({"GDN_PREFILL_VALIDATION_ABI": 1}, ("gdn_fwd_h",)),
    "alu_attn.midsm_ext": ({}, ("midsm_mm",)),
    "alu_attn.quickreduce.qr_gfx1030_vllm034": (
        {"QR_LIFECYCLE_ABI": 4}, ("init_custom_qr", "qr_destroy", "qr_quiesce",
         "qr_close_peers", "qr_get_handle", "qr_open_handles", "qr_device_identity",
         "qr_2shot_threshold", "qr_all_reduce", "qr_max_size", "qr_diag",
         "qr_bufview", "qr_peer_access", "qr_peer_probe", "ALU_AR_VERSION")),
    "alu_attn.siluact_ext": ({"ACT_VALIDATION_ABI": 1}, ("silu_and_mul",)),
    "alu_attn.skinny": ({"SKINNY_TUNING_ABI": 1}, ("skinny_mm", "skinny_mm16", "skinny_tune")),
    "alu_attn.smallm_ext": ({"SMALLM_VALIDATION_ABI": 1}, ("smallm_mm",)),
    "alu_attn.w4a16.alu_w4a16_ext": (
        {"W4A16_ZERO_OFFSET_ABI": 1, "W4A16_BUFFER_ABI": 1},
        ("decode", "prefill", "gemm", "shuffle", "gemv", "ba_gemv", "ba_any",
         "set_capturing", "freeze_capture")),
}
if set(BINDINGS) != set(NATIVE_SOURCES):
    raise RuntimeError("native source and ABI inventories disagree")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def member_name(module, suffix):
    leaf = module.rsplit(".", 1)[-1]
    return module.replace(".", "/") + (".so" if leaf in FIXED_NAMES else suffix)


def elf_header(data):
    """Reject magic-only fixtures, foreign ELF types and truncated ELF headers."""
    require(len(data) >= 64 and data[:7] == b"\x7fELF\x02\x01\x01",
            "expected ELF64 little-endian version 1")
    fields = struct.unpack_from("<HHIQQQIHHHHHH", data, 16)
    kind, machine, version, _, phoff, shoff, _, ehsize, phentsize, phnum, shentsize, shnum, _ = fields
    require((kind, machine, version, ehsize) == (3, 62, 1, 64),
            "expected x86-64 ET_DYN shared object")
    require(phoff >= 64 and phentsize == 56 and 0 < phnum < 65535
            and shoff >= 64 and shentsize == 64 and 0 < shnum < 65535,
            "missing ELF program or section table")
    return phoff + phentsize * phnum, shoff + shentsize * shnum


def inspect_elf(path, leaf):
    path = Path(path)
    with path.open("rb") as stream:
        ends = elf_header(stream.read(64))
    require(max(ends) <= path.stat().st_size, "truncated ELF tables")
    env = dict(os.environ, LC_ALL="C")
    result = subprocess.run(["readelf", "--wide", "--dyn-syms", "--dynamic", str(path)],
                            env=env, capture_output=True, text=True, timeout=60, check=True)
    require(not result.stderr.strip(), "readelf reported an invalid or suspicious ELF object")
    symbols = set()
    identity_export = False
    for line in result.stdout.splitlines():
        parts = line.split()
        # Num Value Size Type Bind Vis Ndx Name
        if len(parts) >= 8 and parts[0].endswith(":") and parts[3:6] == ["FUNC", "GLOBAL", "DEFAULT"] \
                and parts[6] not in ("UND", "ABS"):
            if parts[7].startswith("PyInit_"):
                symbols.add(parts[7])
            if parts[7] == "alu_native_build_identity_v1":
                identity_export = True
    require(symbols == {"PyInit_" + leaf}, f"wrong Python initializer exports for {leaf}: {sorted(symbols)}")
    require(identity_export, f"missing clean-build identity export: {leaf}")
    needed = re.findall(r"\(NEEDED\).*?\[([^\]]+)\]", result.stdout)
    require(all(name and "/" not in name and "\\" not in name for name in needed),
            "ELF contains path-based dependency")
    rpaths = re.findall(r"\((?:RPATH|RUNPATH)\).*?\[([^\]]*)\]", result.stdout)
    for entry in rpaths:
        for part in entry.split(":"):
            require(re.fullmatch(r"(?:\$ORIGIN|\$\{ORIGIN\})(?:/[A-Za-z0-9_.+-]+)*", part)
                    and ".." not in part.split("/"),
                    "unsafe or nonportable embedded loader search path")
    return {"sha256": sha256(path), "bytes": path.stat().st_size,
            "initializer": "PyInit_" + leaf, "needed": sorted(set(needed)),
            "rpath": rpaths}


def verify_native_archive(wheel, suffix=".cpython-312-x86_64-linux-gnu.so"):
    """Inspect actual native libraries without loading or executing them."""
    inventory = {}
    with zipfile.ZipFile(wheel) as archive, tempfile.TemporaryDirectory(prefix="alu-elf-") as tmp:
        names = archive.namelist()
        require(len(names) == len(set(names)), "duplicate wheel members")
        expected = expected_native_members(suffix)
        require({n for n in names if n.endswith(".so") or ".so." in n} == expected,
                "native archive inventory mismatch")
        for module in BINDINGS:
            leaf = module.rsplit(".", 1)[-1]
            member = member_name(module, suffix)
            target = Path(tmp) / (leaf + ".so")
            # Extract only this exact expected member to a fixed temporary filename.
            with archive.open(member) as src, target.open("xb") as dst:
                while block := src.read(1024 * 1024):
                    dst.write(block)
            inventory[member] = inspect_elf(target, leaf)
    return inventory


def check_binding(module, name, expected_id):
    markers, functions = BINDINGS[name]
    if name == "alu_attn._C":
        markers = {**markers, "COMPILER_POLICY_ID": COMPILER_POLICY, "CXX_STANDARD": 20}
    for key, value in markers.items():
        actual = getattr(module, key, None)
        require(type(actual) is type(value) and actual == value,
                f"{name}: incorrect or missing {key}; rebuild matching sources")
    for symbol in functions:
        require(callable(getattr(module, symbol, None)), f"{name}: missing callable {symbol}")
    return {"markers": markers, "callables": list(functions)}


def check_identity(path, expected_id):
    # The extension has already been imported from its verified path. Use a
    # handle to that same shared object, rather than global symbol lookup.
    library = ctypes.CDLL(str(path), mode=os.RTLD_LOCAL | os.RTLD_NOW)
    getter = library.alu_native_build_identity_v1
    getter.argtypes = []
    getter.restype = ctypes.c_char_p
    expected = f"{expected_id}:{COMPILER_POLICY}:cxx20".encode("ascii")
    require(getter() == expected, f"native build identity mismatch: {Path(path).name}")
    return expected.decode("ascii")


def verify_installed_native(expected_id, *, expected_hashes=None, tp=0):
    """Require exact installed files, RECORD hashes, native imports and bindings.

    The optional expected hashes come from the just-built wheel inventory.
    No GPU kernel is launched. tp=0 permits headless ABI-only qualification.
    """
    require(re.fullmatch(r"[0-9a-f]{64}", expected_id), "invalid source build identity")
    require(sys.flags.isolated and not sys.flags.optimize, "use python -I without -O")
    import torch
    require(bool(torch.version.hip), "ROCm PyTorch required")
    if tp:
        require(torch.cuda.is_available() and torch.cuda.device_count() >= tp, "insufficient visible ROCm GPUs")
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    require(suffix == ".cpython-312-x86_64-linux-gnu.so", "wrong target extension suffix")
    dist = metadata.distribution("alu-attn")
    files = dist.files or ()
    records = {str(p): p for p in files}
    require(len(records) == len(files), "duplicate installed distribution records")
    expected = expected_native_members(suffix)
    require({p for p in records if p.endswith(".so") or ".so." in p} == expected,
            "installed native inventory mismatch")
    if expected_hashes is not None:
        require(set(expected_hashes) == expected, "wheel/installed native inventories differ")
    package = import_module("alu_attn")
    package_root = Path(package.__file__).resolve().parent
    require(package_root == Path(dist.locate_file("alu_attn")).resolve()
            and package_root.is_relative_to(Path(sys.prefix).resolve()),
            "engine imported outside its installed distribution/venv")
    require(package.__version__ == dist.version, "installed engine version mismatch")
    results = {}
    for name in BINDINGS:
        member = member_name(name, suffix)
        record = records[member]
        path = Path(dist.locate_file(record))
        require(path.is_file() and not path.is_symlink()
                and path.resolve() == package_root / member.removeprefix("alu_attn/"),
                f"wrong installed extension path: {member}")
        actual_hash = sha256(path)
        encoded = base64.urlsafe_b64encode(bytes.fromhex(actual_hash)).rstrip(b"=").decode("ascii")
        require(record.hash is not None and record.hash.mode == "sha256"
                and record.hash.value == encoded and record.size == path.stat().st_size,
                f"installed RECORD mismatch: {member}")
        if expected_hashes is not None:
            require(actual_hash == expected_hashes[member], f"installed bytes differ from fresh wheel: {member}")
        leaf = name.rsplit(".", 1)[-1]
        print(f"Checking installed native ABI: {name}", flush=True)
        if leaf in FIXED_NAMES:
            # Match the explicit-path loaders without importing the vLLM adapters.
            spec = util.spec_from_file_location(leaf, path)
            require(spec is not None and spec.loader is not None, f"cannot load {member}")
            native = util.module_from_spec(spec)
            spec.loader.exec_module(native)
        else:
            native = import_module(name)
        require(Path(native.__file__).resolve() == path.resolve(), f"import origin mismatch: {member}")
        results[member] = {"sha256": actual_hash, "build_identity": check_identity(path, expected_id),
                           **check_binding(native, name, expected_id)}
    return results
