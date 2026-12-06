# SPDX-License-Identifier: GPL-3.0-only
"""Test activation policy on the actual reserved ROCm device set.

No forced launches on unqualified GPUs. Environment changes here test
policy resolution only, before any host model is initialized.
"""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, required=True)
    a = p.parse_args()
    if os.getenv("ALU_C16_WORKER") != "1" or not sys.flags.isolated or sys.flags.optimize:
        raise RuntimeError("use the isolated qualification runner")
    from alu_attn.hardware import PARTS, component_status, part_forced, probe_hardware
    from alu_attn.platform import resolve_capability

    base = probe_hardware()
    if not base.eligible or base.mode not in ("auto", "override"):
        raise RuntimeError("hardware must be qualified independently of force")
    report = {"baseline": asdict(base), "checks": [], "status": "running"}

    def check(name, condition):
        report["checks"].append({"label": name, "passed": bool(condition)})
        if not condition:
            raise AssertionError(name)

    try:
        cap = resolve_capability()
        check("baseline-platform", cap["_meta"]["platform_eligible"])
        check("baseline-host", cap["_meta"]["host_supported"])
        check("baseline-backend", cap["BACKEND"]["enabled"])
        for part in PARTS:
            check(part + "/eligible", component_status(part, base).eligible)
            with patch.dict(os.environ, {"ALU_FORCE": "1", "ALU_DISABLE": "1"}):
                check(part + "/master-disable-wins", not component_status(part, base).eligible)
                check(part + "/master-force-blocked", not part_forced(part))
            with patch.dict(os.environ, {"ALU_PLATFORM_COMPAT_ONLY": "1", "ALU_FORCE": "1"}):
                check(part + "/compat-disable-wins", not component_status(part, base).eligible)
            with patch.dict(os.environ, {"ALU_FORCE_" + part: "1", "ALU_DISABLE_" + part: "1"}):
                check(part + "/component-disable-wins", not component_status(part, base).eligible)
                check(part + "/component-force-blocked", not part_forced(part))
                for other in PARTS:
                    if other != part:
                        check(part + "/other-" + other, component_status(other, base).eligible)
        with patch.dict(os.environ, {"VLLM_BATCH_INVARIANT": "1", "ALU_FORCE": "1"}):
            cap = resolve_capability()
            check("batch-invariant-platform-retained", cap["_meta"]["platform_eligible"])
            check("batch-invariant-components-disabled",
                  not any(cap[k]["enabled"] for k in cap if k != "_meta"))
            for part in PARTS:
                check(part + "/batch-invariant-force-blocked",
                      not component_status(part, base).eligible and not part_forced(part))
        with patch.dict(os.environ, {"ALU_W4A16_DISABLE": "1", "ALU_FORCE_W4A16": "1"}):
            check("legacy-W4A16-disable", not component_status("W4A16", base).eligible)
        with patch.dict(os.environ, {"ALU_DISABLE": "1", "ALU_FORCE": "1"}):
            cap = resolve_capability()
            check("master-disabled-platform", not cap["_meta"]["platform_eligible"])
            check("master-disabled-components", not any(cap[k]["enabled"] for k in cap if k != "_meta"))
        with patch.dict(os.environ, {"ALU_PLATFORM_COMPAT_ONLY": "1", "ALU_FORCE": "1"}):
            cap = resolve_capability()
            check("compat-platform", cap["_meta"]["platform_eligible"])
            check("compat-components-disabled", not any(cap[k]["enabled"] for k in cap if k != "_meta"))
        report["status"] = "passed"
    except BaseException as exc:
        report["status"] = "failed"
        report["error"] = type(exc).__name__ + ": " + str(exc)
        raise
    finally:
        with a.report.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print("Real-device activation policy checks passed; no forced native execution.")


if __name__ == "__main__":
    main()
