#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Verify pinned public host bytes, exact patch reversibility, and syntax only."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lds_host as lds
import rocm_host as host


def verify(root):
    report = {}
    for with_lds in (False, True):
        rows = {}
        for name in host.modules(with_lds):
            size = lds.SOURCE_SIZE if name == lds.MODULE else host.IDENTITIES[name][0]
            with (root / name).open("rb") as stream:
                raw = stream.read(size + 1)
            changed = ((lds.patch_source(raw) if with_lds else lds.guard_attention(raw))
                       if name == lds.MODULE else host.patch(name, raw))
            rows[name] = host.verify_member(name, changed, with_lds)
        report[lds.VARIANT if with_lds else host.GUARD_VARIANT] = rows
    return {"status": "pinned-rocm-host-sources-verified", "host_commit": lds.HOST_COMMIT,
            "variants": report, "scope": "source identity, reversibility and syntax only"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-root", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(verify(a.source_root), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
