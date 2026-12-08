# SPDX-License-Identifier: GPL-3.0-only
"""C16.12 sealed route selection and worker evidence, without importing torch."""
import json
from pathlib import Path
import re

QR_ROUTES = {"qr-reference": "host", "qr-host-clique": "host-clique",
             "qr-peer-link": "peer-link"}
QR_CANDIDATES = frozenset(("qr-host-clique", "qr-peer-link"))
QR_MARKER = "ALU_C16_QR_EVIDENCE "
# Frozen qualification-only controls, not production tuning changes.
PRECISION_CONTROLS = {"ALU_ALLOW_BF16_FP16_ATTENTION": "0",
                      "ALU_ALLOW_FP16_LOGITS": "0",
                      "ALU_EXPERIMENTAL_FP16_BATCH_BACKWARD": "0"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate_qr_cell(cell):
    arms = set(cell["arms"])
    if not arms.intersection(QR_ROUTES):
        return
    require(cell.get("dtype", "float16") == "float16"
            and cell["tp"] in (2, 4) and cell["profile"] == "qualification",
            "explicit QR arms require FP16 TP2/TP4 qualification profile")
    require("qr-reference" in arms and bool(arms.intersection(QR_CANDIDATES)),
            "QR candidate requires a matched qr-reference arm")
    require(all(cell["arms"].index("qr-reference") < cell["arms"].index(candidate)
                for candidate in arms.intersection(QR_CANDIDATES)),
            "run matched QR reference before candidates")


def qr_controls(cell, arm):
    if arm not in QR_ROUTES:
        return {}
    validate_qr_cell(cell)
    require(arm in cell["arms"], "unsealed QR arm")
    return {"ALU_QR_QUALIFICATION_EVIDENCE": "1", "ALU_DISABLE_CUSTOM_AR": "1",
            "ALU_DISABLE_QUICK_REDUCE": "1" if arm == "qr-reference" else "0",
            "ALU_QR_ALLOW_PCIE": "1" if arm == "qr-peer-link" else "0",
            "ALU_QR_SERIALIZED_GRAPH": "1" if cell["graphs"] and arm in QR_CANDIDATES else "0"}


def qr_route_evidence(log, cell, arm):
    """Require observed TP rank initialization AND actual route submission.

    Read streaming logs, not requested environment or capability banners.
    Capture submissions do not establish physical replay/ordering. Teardown
    hooks are reported independently because the API runner stops a process
    group rather than guaranteeing the host invokes its destroy hook.
    """
    if arm not in QR_ROUTES:
        return None
    validate_qr_cell(cell)
    expected = QR_ROUTES[arm]
    world = cell["tp"]
    records = {}
    groups = set()
    keys = {"group", "rank", "world", "route", "probes", "host_custom_ar", "event", "dtype"}
    with Path(log).open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if QR_MARKER not in line:
                continue
            row = json.loads(line.split(QR_MARKER, 1)[1].strip())
            require(isinstance(row, dict) and set(row) == keys,
                    "malformed QR observation")
            rank, event = row["rank"], row["event"]
            require(isinstance(row["group"], str) and re.fullmatch(r"tp(?::[0-9]+)?", row["group"])
                    and type(rank) is int and 0 <= rank < world
                    and type(row["world"]) is int and row["world"] == world
                    and row["route"] == expected and type(row["probes"]) is int
                    and row["probes"] == (4 if expected == "peer-link" else 0)
                    and row["host_custom_ar"] is False
                    and event in ("init", "native-eager", "native-capture", "host", "close"),
                    "unexpected QR rank/route/probe/host-custom-AR evidence")
            groups.add(row["group"])
            require(len(groups) == 1, "ambiguous TP communicator inventory")
            if event.startswith("native"):
                require(expected != "host" and row["dtype"] == "torch.float16",
                        "unexpected native precision or host-reference dispatch")
                require(cell["graphs"] or event != "native-capture",
                        "capture observed in eager QR diagnostic")
            elif event in ("init", "close"):
                require(row["dtype"] is None, "invalid QR lifecycle evidence")
            else:
                require(isinstance(row["dtype"], str), "missing host payload dtype")
            events = records.setdefault(rank, set())
            require(event not in events and (event == "init" or "init" in events)
                    and "close" not in events, "duplicate or out-of-order QR evidence")
            events.add(event)
    require(set(records) == set(range(world)), "missing QR evidence for one or more TP ranks")
    required = {"init", "host"} if expected == "host" else {
        "init", "native-capture" if cell["graphs"] else "native-eager"}
    require(all(required <= events for events in records.values()),
            "requested QR route did not submit on every rank")
    return {"status": "submission-observed", "route": expected, "world": world,
            "rank_events": {str(rank): sorted(events) for rank, events in sorted(records.items())},
            "close_all_ranks": all("close" in events for events in records.values()),
            "graph_replay": "manual-physical-review-required" if cell["graphs"] else "not-requested",
            "scope": "TP initialization and submission only; not device completion or replay"}
