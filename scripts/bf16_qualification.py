# SPDX-License-Identifier: GPL-3.0-only
"""Conservative identification of the exact observed C16-F06 startup symptom.

A matching signature is a candidate for independent paired review, never a
pass or proof of upstream ownership. No auto-retry or continuation.
"""
from pathlib import Path
import re

MAX_LOG_TAIL = 4 * 1024 * 1024
F06 = re.compile(r"out of resource:\s*shared memory\s*,\s*Required:\s*81920\s*,\s*Hardware limit:\s*65536\b", re.I)
UNSAFE = re.compile(r"illegal memory access|device[- ]side assert|GPU fault|memory access fault|HSA_STATUS_ERROR|HIP error|segmentation fault|GPU reset|watchdog timeout", re.I)


def f06_candidate(cell, report, log):
    if (cell.get("dtype") != "bfloat16" or report.get("requested_model_dtype") != "bfloat16"
            or report.get("status") != "failed" or report.get("startup") != "not-ready"
            or report.get("teardown") != "passed" or report.get("requests") != {}
            or type(report.get("startup_exit_code")) is not int or report["startup_exit_code"] <= 0):
        return None
    path = Path(log)
    if not path.is_file():
        return None
    # Refuse classification if the log exceeds the bound; do not overlook
    # an earlier fault. Full raw logs remain available for manual review.
    with path.open("rb") as stream:
        raw = stream.read(MAX_LOG_TAIL + 1)
    if len(raw) > MAX_LOG_TAIL:
        return None
    content = raw.decode("utf-8", errors="replace")
    if not F06.search(content) or not re.search(r"\btriton\b", content, re.I) or UNSAFE.search(content):
        return None
    return {"finding": "C16-F06", "classification": "host-resource-blocker-candidate",
            "required_lds_bytes": 81920, "hardware_limit_bytes": 65536,
            "matched_failure_review": "required; reset worker before independent counterpart",
            "equivalence": "not-tested"}
