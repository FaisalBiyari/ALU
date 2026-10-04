#!/usr/bin/env python3
"""Summarize compiler warnings/errors; optionally require a warning-free successful wheel build."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import re


def audit(text: str) -> dict:
    counts = Counter()
    groups = Counter()
    examples = {}
    errors = []
    for line_no, line in enumerate(text.splitlines(), 1):
        m = re.search(r"\bwarning:\s*(.*)", line, flags=re.I)
        if m:
            message = m.group(1)
            counts[message] += 1
            if "nan-infinity-disabled" in message:
                group = "infinity_assumptions"
            elif "c++20-extensions" in message:
                group = "cxx20_extensions"
            elif "pragma comment" in message or "unknown-pragmas" in message:
                group = "platform_pragma"
            else:
                group = "other"
            groups[group] += 1
            examples.setdefault(message, {"line": line_no, "text": line.strip()})
        if re.search(r"(?:\bfatal error:|\berror:|^\s*FAILED:|^\s*ninja: build stopped|^Traceback \()", line, flags=re.I):
            errors.append({"line": line_no, "text": line.strip()})
    return {"warning_count": sum(counts.values()), "groups": dict(groups),
            "diagnostics": [{"message": k, "count": v, "first": examples[k]} for k, v in counts.items()],
            "errors": errors,
            "wheel_built": "Successfully built alu_attn" in text or "Successfully built alu-attn" in text}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build-log", required=True, type=Path)
    p.add_argument("--report", type=Path)
    p.add_argument("--fail-on-warning", action="store_true")
    p.add_argument("--require-wheel", action="store_true")
    args = p.parse_args()
    report = audit(args.build_log.read_text(errors="replace"))
    bad = bool(report["errors"] or (args.fail_on_warning and report["warning_count"])
               or (args.require_wheel and not report["wheel_built"]))
    report["status"] = "FAIL" if bad else "PASS"
    print(json.dumps(report, indent=2))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
