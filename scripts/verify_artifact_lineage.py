#!/usr/bin/env python3
"""Legacy artifact-lineage verification for an ALU Platform wheel repackage.

Historical repackaging helper; not the development source-build gate.
Use alu_wheel_contract.py for current source builds. This legacy comparison
cannot establish that a binary was compiled from the current source.

Answers, mechanically, the questions that drift burned twice:
  1. Is every package .py member byte-identical to the canonical source
     tree?  (wheel/tree drift: the wheel or the tree carries stale bytes)
  2. Is every .so byte-identical to the BASE wheel?  (pure-Python
     repackage claim; a diff means you are actually on the kernel path)
  3. Is RECORD self-consistent and are the load-bearing dist-info files
     present?  (entry_points.txt missing = installs clean but is dead)

Usage:
  verify_artifact_lineage.py NEW.whl BASE.whl TREE_PKG_DIR DIST_NAME VERSION

  TREE_PKG_DIR = dir holding the package source as committed, e.g.
                 wheel/alu_attn   (contains __init__.py)
  VERSION      = expected new version, e.g. 0.13.1

Exit code 0 = all checks pass. Prints one PASS/FAIL line per check.
Known intentional exception: __init__.py may differ from the tree ONLY in
the __version__ constant (bumped in-wheel); everything else must be exact.
"""
import base64
import hashlib
import os
import re
import sys
import zipfile


def md5(b):
    return hashlib.md5(b).hexdigest()


def main():
    if len(sys.argv) != 6:
        print(__doc__)
        return 2
    new_whl, base_whl, tree_dir, dist, ver = sys.argv[1:6]
    fails = 0

    def chk(name, ok, detail=""):
        nonlocal fails
        if not ok:
            fails += 1
        print(f"{'PASS' if ok else 'FAIL'}: {name}{' ' + detail if detail else ''}")

    zn = zipfile.ZipFile(new_whl)
    names = zn.namelist()
    bad = zn.testzip()
    chk("zip integrity", bad is None, bad or "")

    # --- RECORD self-consistency
    di = f"{dist}-{ver}.dist-info"
    rec_path = f"{di}/RECORD"
    chk("dist-info present for expected version", rec_path in names,
        "" if rec_path in names else f"no {rec_path}")
    if rec_path in names:
        bad_n = 0
        for line in zn.read(rec_path).decode().splitlines():
            parts = line.split(",")
            if len(parts) != 3 or not parts[1] or parts[0] not in names:
                continue
            d = zn.read(parts[0])
            want = "sha256=" + base64.urlsafe_b64encode(
                hashlib.sha256(d).digest()).rstrip(b"=").decode()
            if parts[1] != want or str(len(d)) != parts[2]:
                bad_n += 1
        chk("RECORD self-consistent", bad_n == 0, f"bad={bad_n}")
    for req in (f"{di}/entry_points.txt", f"{di}/top_level.txt"):
        chk(os.path.basename(req) + " present", req in names)
    meta = zn.read(f"{di}/METADATA") if f"{di}/METADATA" in names else b""
    chk(f"METADATA Version: {ver}", f"Version: {ver}".encode() in meta)
    init = zn.read(f"{dist}/__init__.py") if f"{dist}/__init__.py" in names else b""
    chk("__init__ __version__ bumped", ver.encode() in init)

    # --- kernels byte-identical to base (pure-Python repackage claim)
    zb = zipfile.ZipFile(base_whl)
    def sos(z):
        return {os.path.basename(n): z.read(n) for n in z.namelist()
                if n.endswith(".so")}
    so_n, so_b = sos(zn), sos(zb)
    chk(".so set == base wheel (byte-identical)", so_n == so_b,
        f"n_new={len(so_n)} n_base={len(so_b)}"
        + ("" if so_n == so_b else
           " DIFF:" + str({k for k in set(so_n) | set(so_b)
                           if so_n.get(k) != so_b.get(k)})))

    # --- every package .py member == canonical tree (drift gate)
    drift, missing = [], []
    for n in names:
        if not n.startswith(f"{dist}/") or not n.endswith(".py"):
            continue
        rel = n[len(dist) + 1:]
        tp = os.path.join(tree_dir, rel)
        if not os.path.exists(tp):
            if "/tests/" not in n:
                missing.append(rel)
            continue
        wb = zn.read(n)
        tb = open(tp, "rb").read()
        if wb == tb:
            continue
        if rel == "__init__.py":
            norm_w = re.sub(rb'__version__\s*=\s*["\'][^"\']+["\']', b'V', wb)
            norm_t = re.sub(rb'__version__\s*=\s*["\'][^"\']+["\']', b'V', tb)
            if norm_w == norm_t:
                continue
        drift.append(f"{rel} wheel={md5(wb)[:8]} tree={md5(tb)[:8]}")
    chk("no tree-only files missing from wheel", not missing, str(missing))
    chk("wheel .py members == canonical tree bytes", not drift, "; ".join(drift))

    print(f"{'ALL PASS' if fails == 0 else f'{fails} CHECK(S) FAILED'}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
