#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compare externally captured model states using a sealed logical inventory.

No arbitrary code execution, pickle, or instrumenting the host automatically.
A separately reviewed host diagnostic must provide the captures. This tool
qualifies only the explicitly listed logical positions, not a complete model.
"""
import argparse
from array import array
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_numerics import POLICY, require

HEX = re.compile(r"[0-9a-f]{64}")
IDENT = re.compile(r"[a-zA-Z0-9_-]+")
MAX_RECORD_BYTES = 32 * 1024**2
MAX_TOTAL_BYTES = 512 * 1024**2


def sha(value):
    return isinstance(value,str) and HEX.fullmatch(value) is not None


def read_plan(raw, expected_sha):
    require(sha(expected_sha) and hashlib.sha256(raw).hexdigest()==expected_sha,
            "sealed state plan digest mismatch")
    data=json.loads(raw)
    require(isinstance(data,dict) and set(data)=={
        "schema","commit","model_fingerprint","stack_fingerprint","engine_sha256",
        "addon_sha256","instrumentation_sha256","tp","records"},
        "invalid state plan schema")
    require(type(data["schema"]) is int and data["schema"]==1
            and isinstance(data["commit"],str) and re.fullmatch(r"[0-9a-f]{40}",data["commit"])
            and all(sha(data[k]) for k in ("model_fingerprint","stack_fingerprint",
                    "engine_sha256","addon_sha256","instrumentation_sha256"))
            and type(data["tp"]) is int and data["tp"] in (1,2,4,8),"invalid state provenance")
    records=data["records"]
    require(isinstance(records,dict) and bool(records),"empty state inventory")
    logical=set()
    total=0
    for name,r in records.items():
        require(isinstance(name,str) and IDENT.fullmatch(name)
                and isinstance(r,dict) and set(r)=={
                    "rank","layer","sequence","phase","step","kind","shape","dtype",
                    "prefix_sha256","unchanged_from"},"invalid state record")
        require(type(r["rank"]) is int and 0<=r["rank"]<data["tp"]
                and type(r["layer"]) is int and r["layer"]>=0
                and isinstance(r["sequence"],str) and IDENT.fullmatch(r["sequence"])
                and r["phase"] in ("prefill","decode","reuse","untouched-before","untouched-after")
                and type(r["step"]) is int and r["step"]>=0
                and r["kind"] in ("recurrent","convolution")
                and r["dtype"] in ("float16","float32","bfloat16")
                and sha(r["prefix_sha256"]),"invalid state logical identity")
        key=tuple(r[k] for k in ("rank","layer","sequence","phase","step","kind"))
        require(key not in logical,"duplicate logical state identity")
        logical.add(key)
        shape=r["shape"]
        require(isinstance(shape,list) and shape and len(shape)<=8
                and all(type(n) is int and n>0 for n in shape),"invalid state shape")
        size=4*math.prod(shape)
        require(size<=MAX_RECORD_BYTES,"state record too large")
        total+=size
        prev=r["unchanged_from"]
        require((r["phase"]=="untouched-after")==(prev is not None),
                "untouched-after requires an explicit baseline")
        if prev is not None:
            require(isinstance(prev,str) and prev in records and prev!=name,
                    "invalid unchanged baseline")
            old=records[prev]
            require(old.get("phase")=="untouched-before" and
                    all(old.get(k)==r[k] for k in ("rank","layer","sequence","kind","shape","dtype","prefix_sha256")),
                    "untouched baseline logical identity differs")
    require(total<=MAX_TOTAL_BYTES,"state inventory exceeds bound")
    require({r["rank"] for r in records.values()}==set(range(data["tp"])),
            "state inventory must cover every requested TP rank")
    # Every rank must capture both state kinds and all required phases.
    # This still does not claim every model layer/sequence is covered.
    for rank in range(data["tp"]):
        rows=[r for r in records.values() if r["rank"]==rank]
        for kind in ("recurrent","convolution"):
            require({r["phase"] for r in rows if r["kind"]==kind}==
                    {"prefill","decode","reuse","untouched-before","untouched-after"},
                    "missing required phase or state kind on rank")
    return data


def read_capture(directory, plan, plan_sha, arm):
    root=Path(directory).resolve(strict=True)
    require(root.is_dir(),"capture directory missing")
    manifest=root/"manifest.json"
    require(manifest.is_file() and not manifest.is_symlink(),"capture manifest missing")
    data=json.loads(manifest.read_text())
    require(isinstance(data,dict) and set(data)=={"schema","arm","plan_sha256","records"}
            and data["schema"]==1 and data["arm"]==arm and data["plan_sha256"]==plan_sha
            and isinstance(data["records"],dict) and set(data["records"])==set(plan["records"]),
            "capture provenance or inventory mismatch")
    require({p.name for p in root.iterdir()}=={"manifest.json",*(name+".f32le" for name in plan["records"])},
            "unexpected capture files")
    return root,data["records"]


def read_vector(root, name, meta, expected):
    path=root/(name+".f32le")
    size=4*math.prod(meta["shape"])
    require(sha(expected) and path.is_file() and not path.is_symlink() and path.stat().st_size==size,
            "state file size or digest declaration mismatch")
    with path.open("rb") as stream:
        raw=stream.read(size+1)
    require(len(raw)==size and hashlib.sha256(raw).hexdigest()==expected,"state bytes digest mismatch")
    values=array("f")
    require(values.itemsize==4,"IEEE float32 array required")
    values.frombytes(raw)
    if sys.byteorder!="little":
        values.byteswap()
    require(all(math.isfinite(v) for v in values),"nonfinite model state")
    return values


def state_metrics(reference, active, kind, *, exact=False):
    require(len(reference)==len(active) and len(reference)>0,"state vector size mismatch")
    atol=0 if exact else POLICY[kind+"_atol"]
    rtol=0 if exact else POLICY[kind+"_rtol"]
    total=0.0
    max_abs=max_rel=0.0
    outside=0
    for a,b in zip(reference,active,strict=True):
        require(math.isfinite(a) and math.isfinite(b),"nonfinite model state")
        diff=abs(a-b)
        total+=diff
        max_abs=max(max_abs,diff)
        max_rel=max(max_rel,diff/max(abs(a),1e-12))
        outside+=(diff>atol+rtol*abs(a)
                  or (exact and a==b==0 and math.copysign(1.,a)!=math.copysign(1.,b)))
    return {"status":"failed" if outside else "passed","count":len(reference),
            "atol":atol,"rtol":rtol,"max_abs":max_abs,"mean_abs":total/len(reference),
            "max_rel_floor_1e-12":max_rel,"outside_tolerance":outside,"exact":exact}


def compare(plan, plan_sha, reference, active):
    roots={arm:read_capture(folder,plan,plan_sha,arm)
           for arm,folder in (("compat",reference),("active",active))}
    def load(arm,name):
        root, hashes=roots[arm]
        return read_vector(root,name,plan["records"][name],hashes[name])
    result={"schema":1,"plan_sha256":plan_sha,"policy":POLICY,"status":"running",
            "records":{},"untouched":{},"scope":"reviewed external captures only"}
    for name,meta in sorted(plan["records"].items()):
        a,b=load("compat",name),load("active",name)
        result["records"][name]={"logical":meta,**state_metrics(a,b,meta["kind"])}
        if meta["unchanged_from"] is not None:
            prev=meta["unchanged_from"]
            result["untouched"][name]={
                arm:state_metrics(load(arm,prev),vec,meta["kind"],exact=True)
                for arm,vec in (("compat",a),("active",b))}
    ok=all(x["status"]=="passed" for x in result["records"].values()) and all(
        x["status"]=="passed" for row in result["untouched"].values() for x in row.values())
    result["status"]="bounded-state-gates-passed" if ok else "failed"
    return result


def main():
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan",type=Path,required=True)
    p.add_argument("--plan-sha256",required=True)
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--active",type=Path,required=True)
    p.add_argument("--report",type=Path,required=True)
    a=p.parse_args()
    try:
        plan=read_plan(a.plan.read_bytes(),a.plan_sha256)
        result=compare(plan,a.plan_sha256,a.reference,a.active)
    except (OSError,ValueError,KeyError,TypeError,AttributeError) as exc:
        result={"status":"failed","error":type(exc).__name__+": "+str(exc)}
    with a.report.open("x",encoding="utf-8") as out:
        json.dump(result,out,indent=2,allow_nan=False)
        out.write("\n")
    return 0 if result["status"]=="bounded-state-gates-passed" else 1


if __name__=="__main__":
    sys.exit(main())
