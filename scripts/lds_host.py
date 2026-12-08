# SPDX-License-Identifier: GPL-3.0-only
"""C16.5.1 precision-specific LDS host compatibility. No installed-source edits."""
import ast
import hashlib
from importlib import metadata
from pathlib import Path
import re
import sys
import zipfile

HOST_COMMIT = "62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"
MODULE = "vllm/v1/attention/ops/triton_unified_attention.py"
SOURCE_BLOB = "3cb96878b1246bdc94b9d8b2ed79b95804f83f4a"
SOURCE_SHA256 = "4f376e7a028866d3bff3c28839d0f9ea2e09257d1bfb2e0e666e2fd623bc2ff7"
SOURCE_SIZE = 57487
VARIANT = "c16.5.1-lds-v2"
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
    if not _ALU_LDS_REQUESTED or _ALU_LDS_MASTER_OFF or is_batch_invariant:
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
        logger.info_once(
            f"ALU_LDS_ROUTE dtype={_ALU_LDS_DTYPE} device={q.device} D={head_size} "
            f"mode={'3d' if use_3d else '2d'} "
            f"tile={TILE_SIZE_DECODE if use_3d else TILE_SIZE_PREFILL} stages=1"
        )

'''
ROUTE = re.compile(r"ALU_LDS_ROUTE dtype=(bfloat16|float16) device=(cuda:\d+) D=(128|256|512) mode=(2d|3d) tile=(\d+) stages=1\b")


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
                and cell["arms"] == ["compat", "active"],
                "LDS qualification requires matching dtype, unquantized profile and matched compat/active arms")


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


def patch_source(raw):
    verify_preimage(raw)
    source = raw.decode("utf-8")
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
    original = source.replace(HELPER, "", 1).replace(LAUNCH, "", 1).encode("utf-8")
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


def verify_installed_candidate():
    dist = metadata.distribution("vllm")
    require(re.fullmatch(r"0\.34\.0(?:\+[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*)?",dist.version),
            "LDS host version mismatch")
    path = Path(dist.locate_file(MODULE))
    require(path.is_file() and path.resolve() == path
            and path.is_relative_to(Path(sys.prefix).resolve()), "wrong installed host module")
    raw = path.read_bytes()
    original_source(raw)
    return {"variant": VARIANT, "host_commit": HOST_COMMIT,
            "source_sha256": SOURCE_SHA256, "candidate_sha256": sha_bytes(raw)}


def route_evidence(log, dtype):
    require(dtype in FLAGS, "invalid LDS evidence precision")
    rows = set()
    with Path(log).open(encoding="utf-8",errors="replace") as stream:
        for line in stream:
            for observed, device, head, mode, tile in ROUTE.findall(line):
                require(observed == dtype, "LDS launch precision differs from request")
                require(int(tile) in (1,2,4,8,16), "unexpected LDS tile")
                rows.add((device,int(head),mode,int(tile)))
    require(bool(rows), "no matching LDS launch evidence")
    return [{"dtype":dtype,"device":device,"head_size":head,"mode":mode,"tile":tile,"stages":1}
            for device,head,mode,tile in sorted(rows)]
