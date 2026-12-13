# SPDX-License-Identifier: GPL-3.0-only
"""Source and output inventory for the Linux/ROCm engine build."""
from pathlib import Path
import hashlib
import json
import re
import shutil
import sysconfig
import zipfile

NATIVE_SOURCES = {
    "alu_attn._C": (
        "csrc/dispatch.cpp", "csrc/stream.cu", "csrc/_fwd_shim.cu",
        "csrc/_bwd_shim.cu", "csrc/_dec_shim.cu", "csrc/_gdn_dec_shim.cu",
        "csrc/_gdn_dec_fused_shim.cu", "csrc/_gdn_dec_v4_shim.cu",
        "csrc/_gdn_prefill_shim.cu",
    ),
    "alu_attn.fusednorm_ext": ("alu_fusednorm_hip.hip",),
    "alu_attn.gdn_decode_ext": ("alu_gdn_decode_ext.hip",),
    "alu_attn.gdn_fwd_h_ext": ("gdn_fwd_h_hip.hip",),
    "alu_attn.midsm_ext": ("alu_midsm_ext.hip",),
    "alu_attn.quickreduce.qr_gfx1030_vllm034": ("src/alu_ar/alu_ar_gfx1030_v5.cu",),
    "alu_attn.siluact_ext": ("alu_siluact_hip.hip",),
    "alu_attn.skinny": ("alu_skinny_v2_hip.hip",),
    "alu_attn.smallm_ext": ("alu_smallm_ext.hip",),
    "alu_attn.w4a16.alu_w4a16_ext": ("alu_w4a16.hip", "alu_gemv.hip"),
}
IDENTITY_HEADER = "csrc/alu_build_identity.generated.h"
COMMON_SOURCE = "csrc/alu_build_identity.cpp"
NATIVE_SOURCES = {name: (*sources, COMMON_SOURCE) for name, sources in NATIVE_SOURCES.items()}
FIXED_NAMES = frozenset({"qr_gfx1030_vllm034", "alu_w4a16_ext"})
SUPPORT_FILES = (
    "setup.py", "alu_build_policy.py", "alu_build_manifest.py", "alu_native_contract.py", "README.md",
    "LICENSE", "NOTICE", "LICENSES/Apache-2.0.txt", "LICENSES/vLLM-Apache-2.0.txt", "LICENSES/flash-linear-attention-MIT.txt", "docs/PURITY.md",
    "docs/BUILD.md", "docs/VERSIONING.md", "docs/HARDWARE.md", "docs/ENVIRONMENT.md", "docs/NUMERICS.md", "docs/NATIVE_VALIDATION.md", "docs/QUICKREDUCE.md", "docs/CONCURRENCY.md", "docs/VLLM_INTEGRATION.md", "docs/DEPLOYMENT.md", "docs/CI.md", "MANIFEST.in",
)
LOCAL_INCLUDE = re.compile(r'^\s*#\s*include\s*"([^"\n]+)"', re.MULTILINE)


def native_inputs(root):
    """Resolve the complete local include graph, rejecting missing inputs."""
    root = Path(root).resolve()
    pending = [root / p for sources in NATIVE_SOURCES.values() for p in sources]
    pending.append(root / "csrc/alu_compiler_policy.h")
    seen = set()
    while pending:
        candidate = pending.pop()
        path = candidate.resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise RuntimeError(f"Missing or out-of-tree native input: {candidate}")
        if path in seen:
            continue
        seen.add(path)
        for include in LOCAL_INCLUDE.findall(path.read_text(encoding="utf-8")):
            pending.append(path.parent / include)
    return sorted(p.relative_to(root).as_posix() for p in seen)


def stage_inputs(root):
    """Exact, source-only inputs; the generated identity header is not an input."""
    root = Path(root).resolve()
    package = root / "wheel/alu_attn"
    if not (package / "__init__.py").is_file():
        raise RuntimeError("Missing engine Python package")
    inputs = set(native_inputs(root)) | set(SUPPORT_FILES)
    inputs.update(p.relative_to(root).as_posix() for p in package.rglob("*.py"))
    for rel in sorted(inputs):
        source = root / rel
        if not source.is_file() or source.is_symlink() or not source.resolve().is_relative_to(root):
            raise RuntimeError(f"Missing or unsafe staging input: {rel}")
    return sorted(inputs)


def input_digests(root):
    root = Path(root).resolve()
    return {rel: hashlib.sha256((root / rel).read_bytes()).hexdigest() for rel in stage_inputs(root)}


def build_identity(digests):
    """Canonical digest of native/packaging inputs; independent of absolute paths."""
    return hashlib.sha256(json.dumps(digests, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def native_identity(root):
    """Identity of native sources and build configuration, not documentation."""
    root = Path(root).resolve()
    paths = set(native_inputs(root)) | {"setup.py", "alu_build_manifest.py", "alu_build_policy.py"}
    return build_identity({rel: hashlib.sha256((root / rel).read_bytes()).hexdigest()
                           for rel in sorted(paths)})


def identity_header(identity):
    if not re.fullmatch(r"[0-9a-f]{64}", identity):
        raise ValueError("invalid source identity")
    return '#pragma once\n#define ALU_NATIVE_BUILD_ID "' + identity + '"\n'


def stage_engine(root, destination):
    """Copy only source inputs into a new directory, never shipped binaries."""
    root, destination = Path(root).resolve(), Path(destination).resolve()
    if destination.exists():
        raise RuntimeError("Engine staging directory must not already exist")
    inputs = stage_inputs(root)
    destination.mkdir(parents=True)
    for rel in inputs:
        target = destination / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / rel, target)
    digests = input_digests(destination)
    identity = native_identity(destination)
    (destination / IDENTITY_HEADER).write_text(identity_header(identity), encoding="ascii")
    return digests, identity


def expected_native_members(ext_suffix=None):
    suffix = ext_suffix or sysconfig.get_config_var("EXT_SUFFIX")
    if not suffix or not suffix.endswith(".so"):
        raise RuntimeError("Expected a Linux Python extension suffix")
    return {name.replace(".", "/") + (".so" if name.rsplit(".", 1)[-1] in FIXED_NAMES else suffix)
            for name in NATIVE_SOURCES}


def verify_native_members(wheel_path, ext_suffix=None):
    with zipfile.ZipFile(wheel_path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise RuntimeError("Wheel contains duplicate archive members")
        actual = {name for name in names if name.endswith(".so") or ".so." in name}
        expected = expected_native_members(ext_suffix)
        if actual != expected:
            raise RuntimeError(f"Native wheel inventory mismatch: missing={sorted(expected - actual)}, "
                               f"unexpected={sorted(actual - expected)}")
        for name in sorted(expected):
            with archive.open(name) as member:
                if member.read(4) != b"\x7fELF":
                    raise RuntimeError(f"Not an ELF shared library: {name}")
        if archive.testzip() is not None:
            raise RuntimeError("Wheel contains a corrupt archive member")
    return expected
