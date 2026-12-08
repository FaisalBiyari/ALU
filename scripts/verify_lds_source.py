#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Verify exact upstream LDS preimage and reversible patch without importing it."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lds_host as lds


def verify(raw):
    patched = lds.patch_source(raw)
    lds.require(lds.original_source(patched) == raw, "LDS round trip changed upstream bytes")
    with tempfile.TemporaryDirectory(prefix="alu-lds-preimage-") as tmp:
        wheel = Path(tmp) / "source-fixture.whl"
        # Source-member fixture only, not a built vLLM wheel.
        with zipfile.ZipFile(wheel, "w") as archive:
            archive.writestr(lds.MODULE, patched)
        lds.require(lds.verify_candidate_wheel(wheel)["candidate_sha256"] == lds.sha_bytes(patched),
                    "LDS source-member round trip mismatch")
    return {"status": "pinned-source-verified", "host_commit": lds.HOST_COMMIT,
            "source_blob": lds.git_blob(raw), "source_bytes": len(raw),
            "source_sha256": lds.sha_bytes(raw), "patched_sha256": lds.sha_bytes(patched),
            "patched_bytes": len(patched), "variant": lds.VARIANT,
            "scope": "source integrity and syntax only; no vLLM import, wheel build or GPU test"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True,
                        help="unmodified pinned upstream module (not installed patched source)")
    args = parser.parse_args()
    with args.source.open("rb") as stream:
        raw = stream.read(lds.SOURCE_SIZE + 1)
    print(json.dumps(verify(raw), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
