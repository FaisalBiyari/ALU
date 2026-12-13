# SPDX-License-Identifier: GPL-3.0-only
# Source anchors from Apache-2.0 vLLM code, copyright contributors to the
# vLLM project. See NOTICE and LICENSES/vLLM-Apache-2.0.txt.
"""C16.9 exact host-source compatibility; no installed-source modifications."""
import ast
import base64
import hashlib
from importlib import metadata, import_module
from pathlib import Path
import sys
import zipfile

import lds_host as lds

WARMUP = "vllm/model_executor/warmup/kernel_warmup.py"
INVARIANT = "vllm/model_executor/determinism/batch_invariant.py"
GUARD_VARIANT = "c16.9-rocm-compat-v1"
IDENTITIES = {
    WARMUP: (24109, "bfb04f2c4c2fb82f69e3831665f73c350b1e8313",
             "feb9c9c978fd44d91ada1058c91ed9403dd3f4bf3eb343bb83f3e5d62aede68d"),
    INVARIANT: (50374, "0fa3d77c1d44ec0890dc0f588769cc93d80c1489",
                "5cac9791da31b5331a0378e100ec2c411686dd37796451bb466931f431bed716"),
}
WARMUP_EDITS = (
    ("    from vllm.model_executor.layers.fused_moe.router.bf16x3_router_gemm_sm100 import (  # noqa: E501\n",
     "    # ALU C16.9: guard before importing the CUDA-only implementation.\n"
     "    if not current_platform.is_cuda():\n        return\n"
     "    from vllm.model_executor.layers.fused_moe.router.bf16x3_router_gemm_sm100 import (  # noqa: E501\n"),
    ("    if enable_jit_warmup and current_platform.is_device_capability_family(100):\n",
     "    if enable_jit_warmup and current_platform.is_cuda() and current_platform.is_device_capability_family(100):\n"),
    ("    if current_platform.has_device_capability(90):\n",
     "    if current_platform.is_cuda() and current_platform.has_device_capability(90):\n"),
    ("    if worker.vllm_config.kernel_config.enable_cutedsl_warmup:\n",
     "    if current_platform.is_cuda() and worker.vllm_config.kernel_config.enable_cutedsl_warmup:\n"),
)
GEMM_HELPER = '''# ALU C16.9: fixed FP16 invariant GEMM launch policy.
import os as _alu_inv_os
from vllm.logger import init_logger as _alu_inv_logger_factory
_alu_inv_logger = _alu_inv_logger_factory(__name__)


def _alu_invariant_gemm_config(a, b, default, kind):
    if (_alu_inv_os.environ.get("ALU_CI_ISOLATED_RUNNER") != "1"
            or _alu_inv_os.environ.get("ALU_LDS_DTYPE") != "float16"
            or _alu_inv_os.environ.get("ALU_DISABLE", "").strip().lower()
                not in ("", "0", "false", "no", "off")
            or not envs.VLLM_BATCH_INVARIANT
            or not torch.version.hip or not current_platform.is_rocm()
            or a.device.type != "cuda" or b.device != a.device
            or a.dtype != torch.float16 or b.dtype != torch.float16):
        return None
    props = torch.cuda.get_device_properties(a.device)
    if (str(getattr(props, "gcnArchName", "")).split(":", 1)[0] != "gfx1030"
            or getattr(props, "shared_memory_per_block", None) != 65536):
        return None
    # No M/N/K-dependent bucket choice. Preserve the kernel, output dtype,
    # bias path, and single ordered K loop. Physical exactness is still required.
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    _alu_inv_logger.info_once(
        f"ALU_INVARIANT_GEMM_LDS rank={rank} kind={kind} dtype=float16 "
        "bm=32 bn=64 bk=32 warps=4 stages=1", scope="process")
    return dict(default, BLOCK_SIZE_M=32, BLOCK_SIZE_N=64, BLOCK_SIZE_K=32,
                num_warps=4, num_stages=1)


'''
INVARIANT_EDITS = (
    ("def matmul_persistent(\n", GEMM_HELPER + "def matmul_persistent(\n"),
    ("    matmul_kernel_persistent[grid](\n",
     "    _alu_config = _alu_invariant_gemm_config(a, b, configs[dtype], \"mm\")\n"
     "    matmul_kernel_persistent[grid](\n"),
    ("        **_get_matmul_config(M, N, K, dtype, configs[dtype]),\n",
     "        **(_alu_config if _alu_config is not None else _get_matmul_config(M, N, K, dtype, configs[dtype])),\n"),
    ("    cfg = configs[dtype]\n    # grid = (B, num_tiles_per_matrix)\n",
     "    cfg = _alu_invariant_gemm_config(a, b, configs[dtype], \"bmm\") or configs[dtype]\n"
     "    # grid = (B, num_tiles_per_matrix)\n"),
)


def edits_for(path):
    return WARMUP_EDITS if path == WARMUP else INVARIANT_EDITS


def patch(path, raw):
    size, blob, digest = IDENTITIES[path]
    lds.require((len(raw), lds.git_blob(raw), lds.sha_bytes(raw)) == (size, blob, digest),
                "unreviewed host preimage: " + path)
    source = raw.decode("utf-8")
    for old, new in edits_for(path):
        lds.require(source.count(old) == 1 and new not in source, "host patch anchor changed: " + path)
        source = source.replace(old, new, 1)
    compile(source, path, "exec")
    return source.encode("utf-8")


def original(path, raw):
    source = raw.decode("utf-8")
    for old, new in reversed(edits_for(path)):
        lds.require(source.count(new) == 1, "missing exact host guard: " + path)
        source = source.replace(new, old, 1)
    preimage = source.encode("utf-8")
    lds.require(patch(path, preimage) == raw, "host patch round trip differs")
    return preimage


def modules(with_lds):
    return (WARMUP, lds.MODULE, INVARIANT) if with_lds else (WARMUP, lds.MODULE)


def verify_member(path, raw, with_lds):
    if path == lds.MODULE:
        preimage = lds.original_source(raw) if with_lds else lds.original_guarded_attention(raw)
    else:
        preimage = original(path, raw)
    return {"source_sha256": lds.sha_bytes(preimage), "patched_sha256": lds.sha_bytes(raw),
            "source_blob": lds.git_blob(preimage), "source_bytes": len(preimage)}


def apply(checkout, commit, with_lds):
    lds.require(commit == lds.HOST_COMMIT, "host compatibility requires exact pinned commit")
    root = Path(checkout).resolve(strict=True)
    report = {"variant": lds.VARIANT if with_lds else GUARD_VARIANT, "host_commit": commit, "modules": {}}
    # Validate every preimage before writing any of the disposable checkout.
    pending = {}
    for name in modules(with_lds):
        path = root / name
        lds.require(path.is_file() and path.resolve() == path, "host module missing or redirected")
        raw = path.read_bytes()
        changed = (lds.patch_source(raw) if with_lds else lds.guard_attention(raw)) if name == lds.MODULE else patch(name, raw)
        report["modules"][name] = verify_member(name, changed, with_lds)
        pending[path] = changed
    for path, raw in pending.items():
        path.write_bytes(raw)
    if with_lds:
        report.update(candidate_sha256=report["modules"][lds.MODULE]["patched_sha256"],
                      source_sha256=lds.SOURCE_SHA256, module=lds.MODULE, source_blob=lds.SOURCE_BLOB)
    return report


def verify_stock_preimages(wheel):
    """Check every host module touched by C16 patches against pinned originals.

    This is not proof of the whole vLLM source tree or compiled binary build.
    The independently approved wheel hash/build receipt still establishes scope.
    """
    version = lds.verify_host_wheel_identity(wheel)
    expected = dict(IDENTITIES, **{lds.MODULE: (lds.SOURCE_SIZE, lds.SOURCE_BLOB, lds.SOURCE_SHA256)})
    result = {}
    with zipfile.ZipFile(wheel) as archive:
        for path, identity in expected.items():
            raw = archive.read(path)
            lds.require((len(raw), lds.git_blob(raw), lds.sha_bytes(raw)) == identity,
                        "unmodified pinned host preimage required: " + path)
            result[path] = {"source_sha256": identity[2], "source_blob": identity[1],
                            "source_bytes": identity[0]}
    return {"variant": "pinned-stock-preimages", "host_version": version,
            "host_commit": lds.HOST_COMMIT, "modules": result}


def verify_wheel(wheel, with_lds):
    version = lds.verify_host_wheel_identity(wheel)
    with zipfile.ZipFile(wheel) as archive:
        result = {name: verify_member(name, archive.read(name), with_lds)
                  for name in modules(with_lds)}
        # Guard-only must not silently include invariant GEMM changes.
        if not with_lds:
            raw = archive.read(INVARIANT)
            size, blob, sha = IDENTITIES[INVARIANT]
            lds.require((len(raw), lds.git_blob(raw), lds.sha_bytes(raw)) == (size, blob, sha),
                        "guard-only host contains unreviewed invariant source")
    return {"variant": lds.VARIANT if with_lds else GUARD_VARIANT, "host_version": version,
            "host_commit": lds.HOST_COMMIT, "modules": result}


def verify_installed(with_lds, *, expected_version=None, imports=False):
    distributions = list(metadata.distributions(name="vllm"))
    lds.require(len(distributions) == 1, "expected one installed vLLM distribution")
    dist = distributions[0]
    lds.require(isinstance(dist.version, str) and lds.HOST_VERSION.fullmatch(dist.version)
                and (expected_version is None or expected_version == dist.version),
                "host distribution version mismatch")
    if imports:
        host = import_module("vllm")
        package = Path(dist.locate_file("vllm/__init__.py"))
        lds.require(getattr(host, "__version__", None) == dist.version
                    and Path(host.__file__).resolve() == package.resolve(),
                    "imported vLLM identity differs from distribution")
    result = {}
    for name in modules(with_lds):
        path = Path(dist.locate_file(name))
        lds.require(path.is_file() and path.resolve() == path
                    and path.is_relative_to(Path(sys.prefix).resolve()), "wrong installed host module")
        raw = path.read_bytes()
        rows = [p for p in dist.files or () if str(p) == name]
        encoded = base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).decode("ascii").rstrip("=")
        lds.require(len(rows) == 1 and rows[0].hash is not None
                    and rows[0].hash.mode == "sha256" and rows[0].hash.value == encoded
                    and rows[0].size == len(raw), "host installed RECORD mismatch: " + name)
        result[name] = verify_member(name, raw, with_lds)
        if imports:
            module_name = name.removesuffix(".py").replace("/", ".")
            module = import_module(module_name)
            lds.require(Path(module.__file__).resolve() == path and module.__spec__.origin == str(path),
                        "host imported module origin mismatch: " + name)
            functions = (("kernel_warmup", "_warmup_bf16x3_router_gemm") if name == WARMUP
                         else ("matmul_persistent", "_alu_invariant_gemm_config") if name == INVARIANT
                         else ("unified_attention", "_alu_lds_tiles") if with_lds else ("unified_attention",))
            for attr in functions:
                fn = getattr(module, attr)
                lds.require(fn.__module__ == module_name and Path(fn.__code__.co_filename).resolve() == path,
                            "host imported function origin mismatch: " + attr)
            lds.require(path.read_bytes() == raw, "host module changed during import")
    if not with_lds:
        path = Path(dist.locate_file(INVARIANT))
        lds.require(path.is_file() and path.resolve() == path
                    and path.is_relative_to(Path(sys.prefix).resolve()), "wrong invariant module path")
        size, blob, sha = IDENTITIES[INVARIANT]
        raw = path.read_bytes()
        lds.require((len(raw), lds.git_blob(raw), lds.sha_bytes(raw)) == (size, blob, sha),
                    "guard-only invariant source mismatch")
    return {"variant": lds.VARIANT if with_lds else GUARD_VARIANT, "host_version": dist.version,
            "host_commit": lds.HOST_COMMIT, "modules": result, "import_origin_verified": imports}


def invariant_gemm_evidence(log, tp):
    import re
    marker = "ALU_INVARIANT_GEMM_LDS"
    pattern = re.compile(r"ALU_INVARIANT_GEMM_LDS rank=(\d+) kind=(mm|bmm) dtype=float16 bm=32 bn=64 bk=32 warps=4 stages=1\b")
    rows = set()
    with Path(log).open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if marker not in line:
                continue
            matches = pattern.findall(line)
            lds.require(bool(matches), "malformed invariant GEMM evidence")
            for rank, kind in matches:
                lds.require(0 <= int(rank) < tp, "invalid invariant GEMM rank")
                rows.add((int(rank), kind))
    lds.require({r for r, kind in rows if kind == "mm"} == set(range(tp)),
                "missing fixed invariant matmul evidence on a rank")
    return [{"rank": r, "kind": kind, "tile": [32, 64, 32], "stages": 1, "warps": 4}
            for r, kind in sorted(rows)]
