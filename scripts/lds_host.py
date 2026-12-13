# SPDX-License-Identifier: GPL-3.0-only
# Source anchors from Apache-2.0 vLLM code, copyright contributors to the
# vLLM project. See NOTICE and LICENSES/vLLM-Apache-2.0.txt.
"""C16.5.1 precision-specific LDS host compatibility. No installed-source edits."""
import ast
import base64
from email.parser import BytesParser
import hashlib
from importlib import import_module, metadata
from pathlib import Path
import re
import sys
import zipfile

HOST_COMMIT = "62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"
MODULE = "vllm/v1/attention/ops/triton_unified_attention.py"
SOURCE_BLOB = "3cb96878b1246bdc94b9d8b2ed79b95804f83f4a"
SOURCE_SHA256 = "4f376e7a028866d3bff3c28839d0f9ea2e09257d1bfb2e0e666e2fd623bc2ff7"
SOURCE_SIZE = 57487
VARIANT = "c16.9-lds-v4"
ATTN_GUARD_OLD = "        and current_platform.is_device_capability_family(100)\n"
ATTN_GUARD_NEW = "        and current_platform.is_cuda()\n" + ATTN_GUARD_OLD
HOST_VERSION = re.compile(r"0\.34\.0(?:\+[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*)?")
FLAG = "ALU_LDS_DTYPE"
FLAGS = {"bfloat16": "--lds-bf16", "float16": "--lds-fp16"}
FUNCTION = "def unified_attention(\n"
GRID = "    grid: tuple[Any, ...]\n    if not use_3d:\n"
MARKER = "ALU_LDS_ROUTE"

# Original ALU policy inserted into the pinned Apache-2.0 host module.
# Upstream kernel code and copyright/license notices are not replaced.
HELPER = '''# ALU C16.5.1: precision-specific LDS host launch policy.
import os as _alu_lds_os

_ALU_LDS_DTYPE = _alu_lds_os.environ.get("ALU_LDS_DTYPE", "")
_ALU_LDS_REQUESTED = (
    _ALU_LDS_DTYPE in ("bfloat16", "float16")
    and _alu_lds_os.environ.get("ALU_CI_ISOLATED_RUNNER") == "1"
)
_ALU_LDS_MASTER_OFF = _alu_lds_os.environ.get("ALU_DISABLE", "").strip().lower() not in (
    "", "0", "false", "no", "off"
)


def _alu_lds_tiles(q, k, v, out, *, head_size, block_m, gqa,
                        kv_quant_mode, use_td, output_scale, prefill_tile,
                        decode_tile):
    if not _ALU_LDS_REQUESTED or _ALU_LDS_MASTER_OFF:
        return None
    # The initial invariant scope is FP16 D128, matching the Mistral
    # failure. No batch-dependent tuning, no BF16 or split-K substitution.
    if is_batch_invariant and (_ALU_LDS_DTYPE != "float16" or head_size != 128):
        return None
    dtype = torch.bfloat16 if _ALU_LDS_DTYPE == "bfloat16" else torch.float16
    if (not torch.version.hip or not current_platform.is_rocm()
            or q.device.type != "cuda" or head_size not in (128, 256, 512)
            or block_m != 16 or not 1 <= gqa <= 16
            or use_td or kv_quant_mode != KVQuantMode.NONE or output_scale is not None
            or any(t.device != q.device or t.dtype != dtype
                   for t in (q, k, v, out))):
        return None
    props = torch.cuda.get_device_properties(q.device)
    arch = str(getattr(props, "gcnArchName", "")).split(":", 1)[0]
    lds = getattr(props, "shared_memory_per_block", None)
    if arch != "gfx1030" or lds != 65536:
        return None
    if is_batch_invariant:
        return 16, 16, 1
    # Preserve host mathematics, BLOCK_M/Q and split-K
    # segment count. Both launch and reducer must use the same decode tile.
    return min(prefill_tile, 16), min(decode_tile, 16), 1


'''
LAUNCH = '''    # ALU C16.5.1: after all host tuning and before launch/grid selection.
    _alu_lds = _alu_lds_tiles(
        q, k, v, out, head_size=head_size, block_m=BLOCK_M,
        gqa=num_queries_per_kv, kv_quant_mode=kv_quant_mode, use_td=use_td,
        output_scale=output_scale, prefill_tile=TILE_SIZE_PREFILL,
        decode_tile=TILE_SIZE_DECODE,
    )
    if _alu_lds is not None:
        TILE_SIZE_PREFILL, TILE_SIZE_DECODE, launch_num_stages = _alu_lds
        if is_batch_invariant:
            if use_3d:
                raise RuntimeError("LDS invariant attention requires the host 2D path")
            launch_num_warps = 4
        # Use process scope, not the host logger's local-first-rank default.
        # A device ordinal alone is ambiguous under per-rank visibility masks.
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        logger.info_once(
            f"ALU_LDS_ROUTE dtype={_ALU_LDS_DTYPE} rank={rank} device={q.device} D={head_size} "
            f"mode={'3d' if use_3d else '2d'} "
            f"tile={TILE_SIZE_DECODE if use_3d else TILE_SIZE_PREFILL} stages=1 "
            f"invariant={int(is_batch_invariant)}",
            scope="process",
        )

'''
ROUTE = re.compile(r"ALU_LDS_ROUTE dtype=(bfloat16|float16) rank=(\d+) device=(cuda:\d+) D=(128|256|512) mode=(2d|3d) tile=(\d+) stages=1 invariant=([01])\b")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def add_lds_options(parser):
    group = parser.add_mutually_exclusive_group()
    for dtype, flag in FLAGS.items():
        group.add_argument(flag, dest="lds_dtype", action="store_const", const=dtype,
                           help=f"opt in to LDS-aware {dtype} host attention qualification")


def lds_flag(dtype):
    return FLAGS[dtype]


def validate_lds_cells(dtype, cells, models):
    """Use one precision and matched host controls in an LDS run."""
    require(dtype in FLAGS and bool(cells), "select LDS qualification cells explicitly")
    for cell in cells:
        require(cell.get("dtype", "float16") == dtype
                and cell["profile"] == "qualification"
                and not models[cell["model"]]["int4"]
                and (cell["arms"] == ["compat", "active"]
                     or (dtype == "float16"
                         and cell["arms"] == ["compat", "active", "invariant-compat", "invariant-active"]
                         and cell.get("graphs") is False
                         and cell.get("lds_head_sizes") == [128])),
                "LDS qualification requires matching dtype, unquantized profile and matched arms; "
                "invariant LDS requires eager FP16 D128 and both invariant arms")


def sha_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def git_blob(raw):
    return hashlib.sha1(b"blob " + str(len(raw)).encode("ascii") + b"\0" + raw).hexdigest()


def verify_preimage(raw):
    # SHA-256 is the security/integrity check; Git SHA-1 identifies the
    # exact reviewed repository blob, not a replacement trust mechanism.
    require(len(raw) == SOURCE_SIZE and sha_bytes(raw) == SOURCE_SHA256
            and git_blob(raw) == SOURCE_BLOB,
            "unreviewed LDS host source: size, SHA-256 or Git blob differs")


def guard_attention(raw):
    verify_preimage(raw)
    source = raw.decode("utf-8")
    require(source.count(ATTN_GUARD_OLD) == 1 and ATTN_GUARD_NEW not in source,
            "host CUDA large-head guard anchor changed")
    guarded = source.replace(ATTN_GUARD_OLD, ATTN_GUARD_NEW, 1)
    compile(guarded, MODULE, "exec")
    return guarded.encode("utf-8")


def original_guarded_attention(raw):
    source = raw.decode("utf-8")
    require(source.count(ATTN_GUARD_NEW) == 1, "missing exact CUDA large-head guard")
    original = source.replace(ATTN_GUARD_NEW, ATTN_GUARD_OLD, 1).encode("utf-8")
    require(guard_attention(original) == raw, "guarded attention source mismatch")
    return original


def patch_source(raw):
    source = guard_attention(raw).decode("utf-8")
    require(source.count(FUNCTION) == 1 and source.count(GRID) == 1
            and MARKER not in source, "host launch anchors changed")
    tree = ast.parse(source)
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "unified_attention"]
    require(len(funcs) == 1, "host attention entry point changed")
    fn = funcs[0]
    require({"q","k","v","out","kv_quant_mode","use_td","output_scale"} <=
            {a.arg for a in fn.args.args}, "host attention signature changed")
    calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call) and
             isinstance(n.func, ast.Subscript) and isinstance(n.func.value, ast.Name)]
    for name, tile in (("kernel_unified_attention","tile_size"),("reduce_segments","TILE_SIZE_DECODE")):
        found = [n for n in calls if n.func.value.id == name]
        require(len(found) == 1, "host launch count changed: " + name)
        args = [k.value for k in found[0].keywords if k.arg == "TILE_SIZE"]
        require(len(args) == 1 and isinstance(args[0], ast.Name) and args[0].id == tile,
                "host tile/reducer contract changed: " + name)
    patched = source.replace(FUNCTION, HELPER + FUNCTION, 1).replace(GRID, LAUNCH + GRID, 1)
    compile(patched, MODULE, "exec")
    return patched.encode("utf-8")


def original_source(raw):
    source = raw.decode("utf-8")
    require(source.count(HELPER) == 1 and source.count(LAUNCH) == 1,
            "expected exact LDS host inserts")
    guarded = source.replace(HELPER, "", 1).replace(LAUNCH, "", 1).encode("utf-8")
    original = original_guarded_attention(guarded)
    require(patch_source(original) == raw, "LDS host source mismatch")
    return original


def apply_to_checkout(checkout, commit):
    require(commit == HOST_COMMIT, "LDS host requires exact reviewed vLLM commit")
    path = Path(checkout).resolve(strict=True) / MODULE
    require(path.is_file() and path.resolve() == path, "host source missing or redirected")
    raw = path.read_bytes()
    patched = patch_source(raw)
    path.write_bytes(patched)
    return {"variant": VARIANT, "host_commit": commit, "module": MODULE,
            "source_sha256": sha_bytes(raw), "candidate_sha256": sha_bytes(patched),
            "source_blob": SOURCE_BLOB}


def verify_candidate_wheel(wheel):
    with zipfile.ZipFile(wheel) as archive:
        require(archive.namelist().count(MODULE) == 1, "host wheel module missing or duplicated")
        raw = archive.read(MODULE)
    original_source(raw)
    return {"variant": VARIANT, "host_commit": HOST_COMMIT,
            "source_sha256": SOURCE_SHA256, "candidate_sha256": sha_bytes(raw)}


def verify_host_wheel_identity(wheel):
    """Check the actual wheel identity separately from source-member fixtures."""
    from packaging.utils import parse_wheel_filename
    name, version, _, tags = parse_wheel_filename(Path(wheel).name)
    require(name == "vllm" and HOST_VERSION.fullmatch(str(version))
            and any(t.interpreter == "cp312" and t.platform.endswith("x86_64") for t in tags),
            "wrong vLLM wheel name, version or platform")
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)), "duplicate host wheel members")
        entries = [n for n in names if n.endswith(".dist-info/METADATA")]
        require(len(entries) == 1, "wrong host wheel metadata inventory")
        info = BytesParser().parsebytes(archive.read(entries[0]))
        require(len(info.get_all("Name", [])) == 1 and len(info.get_all("Version", [])) == 1
                and info["Name"].lower() == "vllm" and info["Version"] == str(version),
                "host wheel filename and METADATA identity differ")
    return str(version)


def verify_installed_candidate(*, expected_version=None):
    distributions = list(metadata.distributions(name="vllm"))
    require(len(distributions) == 1, "expected one installed vLLM distribution")
    dist = distributions[0]
    require(isinstance(dist.version, str) and HOST_VERSION.fullmatch(dist.version),
            f"LDS host version mismatch: {dist.version!r}; expected 0.34.0 with optional local label")
    require(expected_version is None or dist.version == expected_version,
            "installed host version differs from approved wheel")
    path = Path(dist.locate_file(MODULE))
    require(path.is_file() and path.resolve() == path
            and path.is_relative_to(Path(sys.prefix).resolve()), "wrong installed host module")
    raw = path.read_bytes()
    original_source(raw)
    records = [p for p in dist.files or () if str(p) == MODULE]
    require(len(records) == 1, "expected one LDS source RECORD entry")
    record = records[0]
    encoded = base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).decode("ascii").rstrip("=")
    require(record.hash is not None and record.hash.mode == "sha256"
            and record.hash.value == encoded and record.size == len(raw),
            "LDS installed source differs from RECORD")
    return {"variant": VARIANT, "host_commit": HOST_COMMIT, "host_version": dist.version,
            "source_sha256": SOURCE_SHA256, "candidate_sha256": sha_bytes(raw),
            "module_path": str(path)}


def verify_imported_candidate(*, expected_version=None):
    """Call only in an SDK-prepared isolated worker, not the controller."""
    result = verify_installed_candidate(expected_version=expected_version)
    host = import_module("vllm")
    require(getattr(host, "__version__", None) == result["host_version"],
            "imported vLLM version differs from installed METADATA")
    expected_package = Path(result["module_path"]).parents[4] / "vllm" / "__init__.py"
    require(Path(host.__file__).resolve() == expected_package.resolve(),
            "imported vLLM package origin mismatch")
    name = MODULE.removesuffix(".py").replace("/", ".")
    module = import_module(name)
    path = Path(result["module_path"])
    require(Path(module.__file__).resolve() == path
            and getattr(module.__spec__, "origin", None) == str(path),
            "imported LDS module origin mismatch")
    for fn in (module.unified_attention, module._alu_lds_tiles):
        require(fn.__module__ == name and Path(fn.__code__.co_filename).resolve() == path,
                "imported LDS function origin mismatch")
    require(sha_bytes(path.read_bytes()) == result["candidate_sha256"],
            "LDS source changed during import")
    result["import_origin_verified"] = True
    return result


def validate_lds_head_sizes(heads):
    require(isinstance(heads, list) and bool(heads)
            and all(type(head) is int and head in (128, 256, 512) for head in heads)
            and len(set(heads)) == len(heads),
            "LDS head sizes must be a nonempty distinct subset of 128, 256, 512")


def route_evidence(log, dtype, *, tp=1, heads=None, invariant=False):
    require(dtype in FLAGS, "invalid LDS evidence precision")
    require(type(tp) is int and tp in (1, 2, 4, 8), "invalid LDS evidence TP")
    if heads is not None:
        validate_lds_head_sizes(heads)
    rows = set()
    with Path(log).open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            matches = ROUTE.findall(line)
            if MARKER in line:
                require(bool(matches), "malformed or old LDS launch evidence")
            for observed, rank, device, head, mode, tile, inv in matches:
                require(inv == str(int(invariant)), "LDS invariance evidence differs from request")
                if invariant:
                    require(dtype == "float16" and head == "128" and mode == "2d" and tile == "16",
                            "unexpected invariant attention configuration")
                require(observed == dtype, "LDS launch precision differs from request")
                require(0 <= int(rank) < tp, "unexpected LDS worker rank")
                require(int(tile) in (1, 2, 4, 8, 16), "unexpected LDS tile")
                rows.add((int(rank), device, int(head), mode, int(tile)))
    require(bool(rows), "no matching LDS launch evidence")
    for rank in range(tp):
        seen = {head for r, _, head, _, _ in rows if r == rank}
        require(bool(seen), f"missing LDS launch evidence for rank {rank}")
        if heads is not None:
            require(set(heads) <= seen, f"missing LDS head-size evidence for rank {rank}: {sorted(set(heads)-seen)}")
    return [{"dtype": dtype, "rank": rank, "device": device, "head_size": head,
             "mode": mode, "tile": tile, "stages": 1, "invariant": invariant}
            for rank, device, head, mode, tile in sorted(rows)]
