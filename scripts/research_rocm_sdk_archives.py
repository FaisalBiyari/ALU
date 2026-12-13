#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Inspect exact public SDK/device/bootstrap wheel candidates as inert archives."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parent))
from qualification_evidence import read_evidence_json
from research_rocm_archives import (index,download,TARGET,SDK_NAMES,DEVICE_NAMES,require)
from verify_dependency_wheelhouse import inspect_wheel,target_environment

ROOT=Path(__file__).resolve().parents[1]
MAX_ARCHIVE=2*1024**3
EXPECTED={**{name:{"10.0.0"} for name in SDK_NAMES},
          DEVICE_NAMES[0]:{"2.13.0+rocm10.0.0"},
          DEVICE_NAMES[1]:{"0.28.0+rocm10.0.0"},
          "rocm-bootstrap":{"0.1.0","0.2.0","0.3.0"}}
KNOWN_FAILURES={"download exceeds bound","download deadline exceeded",
                "publisher hash mismatch","incomplete download",
                "wheel expansion exceeds bound","unsafe or duplicate wheel member",
                "incomplete wheel RECORD","wheel RECORD mismatch","invalid or duplicate RECORD row",
                "unsupported RECORD hash","wheel filename and internal tags differ"}


def approved_rows(value):
    rows=value["supplemental_index_rows"]
    require(value["scope"]=="public-research-observation-not-install-lock"
            and isinstance(rows,list) and len(rows)==9,"unreviewed SDK inventory")
    identities={(row["name"],row["version"]) for row in rows}
    require(identities=={(n,v) for n,vs in EXPECTED.items() for v in vs},
            "SDK inventory identities differ")
    require(len({r["filename"] for r in rows})==len(rows),"duplicate SDK wheel")
    return rows


def inspect(row,root,env,tags):
    directory=Path(tempfile.mkdtemp(dir=root))
    try:
        found=index(row["name"],[row["version"]],tags)
        candidates=[x for x in found if x["filename"]==row["filename"]]
        require(len(candidates)==1 and candidates[0]["url"]==row["url"],
                "listed SDK artifact identity changed")
        selected=candidates[0]
        require(row["index_sha256"] is None or selected["index_sha256"]==row["index_sha256"],
                "publisher digest changed")
        path,observed=download(selected,directory,MAX_ARCHIVE)
        result=inspect_wheel(path,dict(observed,publisher_evidence_sha256=selected["index_document_sha256"]),env,tags)
        require(result["name"]==row["name"] and result["version"]==row["version"],
                "SDK metadata identity differs")
        result.pop("license_metadata",None)
        return {**observed,**result,
                "prior_index_document_sha256":row["index_document_sha256"],
                "status":"ARCHIVE_RECORD_VERIFIED"}
    except Exception as exc:
        failure=str(exc) if str(exc) in KNOWN_FAILURES else type(exc).__name__
        return {**row,"status":"INSPECTION_BLOCKED","reason":failure}
    finally:
        shutil.rmtree(directory)


def main():
    os.umask(0o077)
    observation=read_evidence_json(ROOT/"ci/rocm100-research-observations.json",2*1024**2)
    rows=approved_rows(observation)
    env,tags=target_environment(TARGET)
    with tempfile.TemporaryDirectory(prefix="alu-rocm-sdk-review-") as tmp:
        require(shutil.disk_usage(tmp).free>=2*MAX_ARCHIVE+1024**3,
                "insufficient bounded archive scratch")
        with ThreadPoolExecutor(max_workers=2) as pool:
            result=list(pool.map(lambda row:inspect(row,tmp,env,tags),rows))
    complete=sum(r["status"]=="ARCHIVE_RECORD_VERIFIED" for r in result)
    print(json.dumps({"schema":1,"scope":"public-rocm-sdk-archive-research-only",
                      "requested":len(rows),"archive_verified":complete,"rows":result,
                      "production_lock_approved":False},sort_keys=True,ensure_ascii=True))
    return 0 if complete==len(rows) else 2


if __name__=="__main__":
    raise SystemExit(main())
