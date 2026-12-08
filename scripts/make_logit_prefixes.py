#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Build exact teacher-forced prefixes from hash-approved private serving results."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_serving_matrix import ARMS, read_plan, model_fingerprint, exact_ids, arm_controls
from run_full_logit_qualification import bounded_json, MAX_CONTROL_BYTES, MAX_CAPTURE_BYTES
from model_numerics import require, finite_vector
from alu_deploy import digest
from logit_memory import MAX_BATCHED_TOKENS


def read_approved(path,sha,limit):
    require(isinstance(sha,str) and re.fullmatch(r"[0-9a-f]{64}",sha)
            and digest(path)==sha,"approved serving evidence SHA-256 mismatch")
    return bounded_json(path,limit)


def make_prefixes(reference,candidate,*,max_tokens=512,positions=None,self_concurrent=False):
    require(type(max_tokens) is int and 32<=max_tokens<=MAX_BATCHED_TOKENS,
            "invalid prefix token budget")
    mapping=({name:"concurrent-"+name for name in ("short","math","code")}
             if self_concurrent else {name:name for name in reference})
    require(bool(mapping) and set(mapping)<=set(reference)
            and set(mapping.values())<=set(candidate),"incomplete matched source requests")
    if not self_concurrent:
        require(set(reference)==set(candidate),"source request inventory differs")
    candidates=[]
    for name,other in mapping.items():
        a,b=reference[name],candidate[other]
        ids=exact_ids(a["prompt_token_ids"])
        require(ids==b["prompt_token_ids"],"source prompt histories differ")
        r,c=finite_vector(a["prompt_logprobs"]),finite_vector(b["prompt_logprobs"])
        require(len(r)==len(c)==len(ids)-1,"source teacher-forced positions differ")
        for pos,(x,y) in enumerate(zip(r,c,strict=True),1):
            candidates.append((ids[:pos] if positions and f"{name}@{pos}" in positions else None,
                  {"source_request":name,"candidate_request":other,"position":pos,
                   "token_id":ids[pos],"reference_logprob":x,"candidate_logprob":y,
                   "abs_delta_nats":abs(x-y)}))
    if positions:
        require(len(positions)==3 and len(set(positions))==3,"select exactly three distinct target positions")
        selected=[(ids,row) for ids,row in candidates if ids is not None]
        require(len(selected)==3,"requested source position not found")
    else:
        selected=[]
        seen=set()
        for _,row in sorted(candidates,key=lambda p:(-p[1]["abs_delta_nats"],
                                p[1]["source_request"],p[1]["position"])):
            ids=reference[row["source_request"]]["prompt_token_ids"][:row["position"]]
            if tuple(ids) in seen:
                continue
            seen.add(tuple(ids))
            selected.append((ids,row))
            if len(selected)==3:
                break
    require(len(selected)==3 and len({tuple(ids) for ids,_ in selected})==3,
            "three distinct exact source prefixes required")
    require(sum(len(ids) for ids,_ in selected)<=max_tokens,
            "target prefixes exceed diagnostic budget; choose explicit positions or raise the bounded cap; no truncation")
    prompts={}
    targets={}
    for i,(ids,row) in enumerate(selected,1):
        name=f"tail-{i:02d}"
        prompts[name]=ids
        targets[name]=row
    return prompts,targets


def main():
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--matrix",type=Path,required=True)
    p.add_argument("--matrix-sha256",required=True)
    p.add_argument("--plan",type=Path,required=True)
    p.add_argument("--plan-sha256",required=True)
    p.add_argument("--cell",required=True)
    p.add_argument("--reference-arm",choices=sorted(ARMS),default="compat")
    p.add_argument("--active-arm",choices=sorted(ARMS),default="active")
    p.add_argument("--reference-sha256",required=True)
    p.add_argument("--active-sha256",required=True)
    p.add_argument("--self-concurrent",action="store_true")
    p.add_argument("--position",action="append",default=[],help="exact request@position, three total")
    p.add_argument("--max-batched-tokens",type=int,default=512)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    matrix=read_approved(a.matrix,a.matrix_sha256,MAX_CAPTURE_BYTES)
    plan=read_plan(a.plan,8,a.plan_sha256)
    require(matrix["plan_sha256"]==a.plan_sha256,"source matrix and plan differ")
    cells=[c for c in plan["cells"] if c["id"]==a.cell]
    require(len(cells)==1,"source cell missing")
    cell=cells[0]
    require(a.reference_arm in cell["arms"] and a.active_arm in cell["arms"]
            and (a.reference_arm==a.active_arm)==a.self_concurrent,"invalid source comparison arms")
    model=model_fingerprint(plan["models"][cell["model"]])
    require(matrix["models"][cell["model"]]["fingerprint"]==model,"source model fingerprint differs")
    def arm(name,sha):
        expected=f"{a.cell}/{name}/result.json"
        require(matrix["cells"][a.cell]["arms"][name]["evidence"]==expected,
                "source arm evidence path differs")
        row=read_approved(a.matrix.parent/expected,sha,MAX_CAPTURE_BYTES)
        require(row["startup"]=="passed" and row["teardown"]=="passed"
                and row["route_request"]==arm_controls(cell,name),"incomplete source serving arm")
        return row["requests"]
    r=arm(a.reference_arm,a.reference_sha256)
    c=arm(a.active_arm,a.active_sha256)
    prompts,targets=make_prefixes(r,c,max_tokens=a.max_batched_tokens,
                                  positions=a.position,self_concurrent=a.self_concurrent)
    source={"commit":matrix["commit"],"matrix_sha256":a.matrix_sha256,
            "plan_sha256":a.plan_sha256,"cell":a.cell,"reference_arm":a.reference_arm,
            "active_arm":a.active_arm,"reference_sha256":a.reference_sha256,
            "active_sha256":a.active_sha256,"self_concurrent":a.self_concurrent}
    with a.output.open("x",encoding="utf-8") as stream:
        json.dump({"model_fingerprint":model,"prompts":prompts,"targets":targets,"source":source},
                  stream,indent=2,allow_nan=False)
        stream.write("\n")
    print("Private diagnostic prefix SHA-256:",digest(a.output))


if __name__=="__main__":
    main()
