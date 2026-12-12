# SPDX-License-Identifier: GPL-3.0-only
"""Bound the offline diagnostic, and verify physical VRAM drain without HIP imports.

These are conservative qualification limits, not an allocator/peak-memory proof.
The whole VM must be reserved. No GPU reset, eviction, or unrelated signals.
"""
import hashlib
import json
import math
from pathlib import Path
import re
import time

from model_numerics import require
from qualification_runtime import require_idle, save_json

MIB = 1024**2
GIB = 1024**3
MAX_BATCHED_TOKENS = 2048
DEFAULT_BATCHED_TOKENS = 512
MAX_IDLE_USED = GIB
DRAIN_SLOP = 128 * MIB
MIN_HEADROOM = GIB
# Allow for model-dtype and fp32 logits, indices, scores, and copies/workspace.
# The estimate deliberately exceeds the raw fp32 tensor size; it is not a
# promise about the host compiler/topk implementation's exact peak.
BYTES_PER_VOCAB_ELEMENT = 32
BDF = re.compile(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]")


def fingerprint(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def hardware_memory(root=Path("/sys/class/drm")):
    require(root.is_dir(), "DRM VRAM inventory unavailable")
    rows = {}
    for card in sorted(root.glob("card*")):
        if not re.fullmatch(r"card\d+", card.name):
            continue
        device = card / "device"
        if not device.is_dir() or not (device/"vendor").is_file() or (device/"vendor").read_text().strip() != "0x1002":
            continue
        path = device.resolve(strict=True)
        require(BDF.fullmatch(path.name) is not None, "AMD DRM device has no PCI identity")
        total = int((device/"mem_info_vram_total").read_text())
        used = int((device/"mem_info_vram_used").read_text())
        require(total > 0 and 0 <= used <= total and path.name not in rows,
                "invalid or duplicate AMD VRAM telemetry")
        rows[path.name] = {"total_bytes":total, "used_bytes":used}
    require(bool(rows), "no AMD VRAM telemetry; cannot verify memory release")
    return rows


def validate_memory_inventory(rows, *, minimum_devices=1, expected_devices=None):
    """Reject empty, malformed or impossible telemetry, including offline receipts."""
    require(isinstance(rows, dict) and len(rows) >= minimum_devices
            and (expected_devices is None or len(rows) == expected_devices),
            "DRM GPU inventory differs from reservation")
    for bdf, row in rows.items():
        require(isinstance(bdf, str) and BDF.fullmatch(bdf) is not None
                and isinstance(row, dict) and set(row) == {"total_bytes","used_bytes"}
                and type(row["total_bytes"]) is int and type(row["used_bytes"]) is int
                and row["total_bytes"] > 0 and 0 <= row["used_bytes"] <= row["total_bytes"],
                "invalid AMD VRAM telemetry")
    return rows


def idle_baseline(expected, *, read=hardware_memory, idle=require_idle):
    idle()
    rows = read()
    # Deliberately require the whole visible DRM inventory to match reservation.
    # Extra devices or missing telemetry need a separately isolated VM.
    validate_memory_inventory(rows, expected_devices=expected)
    require(all(r["used_bytes"] <= MAX_IDLE_USED for r in rows.values()),
            "idle VRAM exceeds 1 GiB on a device; inspect/reset reserved host")
    idle()
    return rows


def memory_within(baseline, actual):
    validate_memory_inventory(baseline)
    validate_memory_inventory(actual)
    require(all(v["used_bytes"] <= MAX_IDLE_USED for v in baseline.values()),
            "invalid non-idle VRAM baseline")
    require(set(actual)==set(baseline) and all(actual[k]["total_bytes"] == v["total_bytes"]
                for k,v in baseline.items()), "AMD VRAM device inventory changed")
    return all(abs(actual[k]["used_bytes"]-v["used_bytes"]) <= DRAIN_SLOP
               and actual[k]["used_bytes"] <= MAX_IDLE_USED for k,v in baseline.items())


def wait_memory_release(baseline, receipt, *, timeout=150, read=hardware_memory,
                        idle=require_idle, now=time.monotonic, sleep=time.sleep):
    """Require consecutive stable observations and KFD idleness. Retain failures."""
    require(0 <= timeout <= 300, "invalid VRAM drain timeout")
    deadline = now()+timeout
    row = {"status":"checking", "baseline":baseline, "last":None,
           "tolerance_bytes":DRAIN_SLOP, "stable_samples":0}
    try:
        idle()
        while True:
            actual = read()
            row["last"] = actual
            row["stable_samples"] = row["stable_samples"]+1 if memory_within(baseline,actual) else 0
            if row["stable_samples"] >= 3:
                idle()
                row["status"] = "passed"
                return row
            if now() >= deadline:
                raise RuntimeError("VRAM did not return to its idle baseline; reset/review before another arm")
            sleep(min(.5, max(0,deadline-now())))
    except BaseException as exc:
        row.update(status="failed",error=type(exc).__name__+": "+str(exc))
        raise
    finally:
        save_json(receipt,row)


def memory_envelope(cell, prompts, vocab, baseline, *, batched_tokens=DEFAULT_BATCHED_TOKENS,
                    requested_gmu=None):
    validate_memory_inventory(baseline, minimum_devices=cell.get("tp",1))
    require(all(v["used_bytes"] <= MAX_IDLE_USED for v in baseline.values()),
            "invalid non-idle VRAM baseline")
    require(type(vocab) is int and 1 < vocab <= 300000, "invalid diagnostic vocab")
    require(type(batched_tokens) is int and 32 <= batched_tokens <= MAX_BATCHED_TOKENS
            and batched_tokens <= cell["mbt"], "diagnostic batched-token cap outside bounds")
    # Preserve three distinct prompts, not truncate the failing prefix to fit.
    # Require enough token budget for their full combined prefill; actual
    # scheduler grouping still requires evidence from the instrumented run.
    require(sum(map(len,prompts.values())) <= batched_tokens,
            "combined diagnostic prefixes exceed batched-token cap; choose a reviewed larger cap")
    longest=max(map(len,prompts.values()))
    max_len=min(cell["max_len"],max(256,longest+2))
    require(max_len >= longest+2 and max_len <= 8192, "diagnostic context outside sealed plan")
    # Some host versions reject a token budget larger than max_num_seqs * context.
    max_len=min(cell["max_len"],max(max_len,math.ceil(batched_tokens/3)))
    require(batched_tokens<=3*max_len,"diagnostic batched-token cap exceeds bounded context capacity")
    reserve=MIN_HEADROOM + BYTES_PER_VOCAB_ELEMENT*vocab*batched_tokens
    # Account for the largest reported idle usage, not only nominal capacity.
    cap=min((r["total_bytes"]-r["used_bytes"]-reserve)/r["total_bytes"]
            for r in baseline.values())
    # Quantize downward so a fractional configuration never rounds up the cap.
    cap=math.floor(min(cap,cell["gmu"])*1000)/1000
    gmu=cap if requested_gmu is None else requested_gmu
    require(type(gmu) in (int,float) and math.isfinite(gmu) and 0 < gmu <= cap,
            "requested diagnostic GPU memory utilization exceeds conservative envelope")
    return {"vocab":vocab,"max_num_batched_tokens":batched_tokens,"max_model_len":max_len,
            "max_num_seqs":3,"gpu_memory_utilization":gmu,"gmu_cap":cap,
            "reserved_outside_profile_bytes":reserve,"bytes_per_vocab_element":BYTES_PER_VOCAB_ELEMENT,
            "min_headroom_bytes":MIN_HEADROOM,"enable_extensible_kv_cache":False,
            "scope":"bounded eager diagnostic; allocation peak and capacity still require physical validation"}


def host_fingerprint(hardware, baseline, machine_id=Path("/etc/machine-id")):
    # Private evidence only. Do not publish even a hashed stable host ID.
    identity=machine_id.read_text().strip()
    require(re.fullmatch(r"[0-9a-f]{32}",identity) is not None, "host identity unavailable")
    return fingerprint({"host_identity_sha256":hashlib.sha256(identity.encode("ascii")).hexdigest(),
                        "stack":hardware["stack"],"hardware_mode":hardware["hardware_mode"],
                        "devices":hardware["devices"],"peer_access":hardware["peer_access"],
                        "drm_totals":{k:v["total_bytes"] for k,v in baseline.items()},
                        "native_identity":hardware["native_identity"]})
