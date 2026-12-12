#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Build exact teacher-forced prefixes from hash-approved private serving results."""
import argparse
import json
import os
from pathlib import Path
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_serving_matrix import (ARMS, CORPUS, SEED, read_plan, model_fingerprint,
                                exact_ids, arm_controls, finite_probability)
from run_full_logit_qualification import MAX_CAPTURE_BYTES
from qualification_evidence import (MAX_CONTROL_BYTES, NAME, SHA256, read_evidence_json,
                                    validate_target_metadata)
from qualification_policy import PRECISION_CONTROLS
from model_numerics import POLICY, require, finite_vector
from alu_deploy import digest
from logit_memory import MAX_BATCHED_TOKENS


def read_approved(path,sha,limit):
    require(isinstance(sha, str) and SHA256.fullmatch(sha),
            "approved serving evidence SHA-256 mismatch")
    return read_evidence_json(path,limit,sha256=sha,label="approved serving evidence")


def prompt_values(row):
    require(isinstance(row,dict),"malformed source request")
    ids=exact_ids(row["prompt_token_ids"])
    values=finite_vector(row["prompt_logprobs"])
    require(len(values)==len(ids)-1,"source teacher-forced positions differ")
    for value in values:
        finite_probability(value)
    return ids,values


def request_origins():
    return {**{name:name for name in CORPUS},"warm-repeat":"short",
            **{"concurrent-"+name:name for name in ("short","math","code")}}


def validate_source_arm(row, step, matrix, cell, cell_report, name, approved_sha, prompts=None):
    dtype=cell.get("dtype","float16")
    require(step.get("status") in ("api-regression-passed","failed")
            and row.get("status")==step["status"]
            and row.get("startup")=="passed" and row.get("teardown")=="passed"
            and row.get("process_group_and_idle","passed")=="passed"
            and row.get("route_request")==arm_controls(cell,name)
            and row.get("requested_model_dtype")==dtype
            and row.get("requested_cache_dtype")==("auto" if dtype=="bfloat16" else "float16")
            and row.get("lds_dtype")==matrix.get("lds_dtype")
            and row.get("rocm_host_compat",False)==matrix.get("rocm_host_compat",False),
            "incomplete or mismatched source serving arm")
    if "result_sha256" in step:
        require(step["result_sha256"]==approved_sha,"source matrix arm digest differs")
    requests=row["requests"]
    origins=request_origins()
    require(isinstance(requests,dict) and bool(requests) and set(requests)<=set(origins),
            "unexpected or empty source request inventory")
    for request, evidence in requests.items():
        ids,_=prompt_values(evidence)
        origin=origins[request]
        require(len(ids)==cell_report["prompt_lengths"][origin],
                "source prompt length differs from sealed matrix")
        if prompts is not None:
            require(ids==prompts[origin],"source prompt IDs differ from sealed prompt inventory")
        if origin in requests:
            require(ids==exact_ids(requests[origin]["prompt_token_ids"]),
                    "source repeated prompt history differs")
    return requests


def source_prefixes(matrix_path,matrix_sha,plan_path,plan_sha,cell_name,reference_arm,
                    active_arm,reference_sha,active_sha,*,max_tokens=512,positions=None,
                    self_concurrent=False):
    matrix=read_approved(matrix_path,matrix_sha,MAX_CAPTURE_BYTES)
    plan=read_plan(plan_path,8,plan_sha)
    require(isinstance(matrix,dict) and type(matrix.get("schema")) is int and matrix["schema"]==1
            and isinstance(matrix.get("commit"),str) and re.fullmatch(r"[0-9a-f]{40}",matrix["commit"])
            and matrix.get("plan_sha256")==plan_sha and matrix.get("seed")==SEED
            and matrix.get("numerical_policy")==POLICY and matrix.get("status") not in (None,"running")
            and ("precision_controls" not in matrix or matrix["precision_controls"]==PRECISION_CONTROLS),
            "source matrix policy, provenance or plan differs")
    cells=[c for c in plan["cells"] if c["id"]==cell_name]
    require(len(cells)==1 and cell_name in matrix["selected_cells"],"source cell missing or not selected")
    cell=cells[0]
    require(reference_arm in cell["arms"] and active_arm in cell["arms"]
            and (reference_arm==active_arm)==self_concurrent
            and (not self_concurrent or reference_sha==active_sha),"invalid source comparison arms")
    model=model_fingerprint(plan["models"][cell["model"]])
    require(matrix["models"][cell["model"]]["fingerprint"]==model,"source model fingerprint differs")
    cell_report=matrix["cells"][cell_name]
    lengths=cell_report["prompt_lengths"]
    require(cell_report.get("requested_dtype")==cell.get("dtype","float16")
            and isinstance(lengths,dict) and set(lengths)==set(CORPUS)
            and all(type(n) is int and 1<n<=cell["max_len"]-32 for n in lengths.values()),
            "source cell precision or prompt inventory differs")
    folder=Path(matrix_path).parent/cell_name
    prompts=None
    if "prompt_ids_sha256" in cell_report:
        prompts=read_approved(folder/"prompt_ids.json",cell_report["prompt_ids_sha256"],MAX_CAPTURE_BYTES)
        require(isinstance(prompts,dict) and set(prompts)==set(lengths)
                and all(len(exact_ids(ids))==lengths[n] for n,ids in prompts.items()),
                "sealed prompt inventory differs")
    def arm(name,sha):
        expected=f"{cell_name}/{name}/result.json"
        step=cell_report["arms"][name]
        require(step.get("evidence")==expected,"source arm evidence path differs")
        row=read_approved(folder/name/"result.json",sha,MAX_CAPTURE_BYTES)
        return validate_source_arm(row,step,matrix,cell,cell_report,name,sha,prompts)
    reference=arm(reference_arm,reference_sha)
    candidate=reference if self_concurrent else arm(active_arm,active_sha)
    # Automatic tail ranking must see the entire relevant inventory. A
    # partial failed arm can still supply explicitly approved positions.
    if not positions and not self_concurrent:
        require(set(reference)==set(candidate)==set(request_origins()),
                "incomplete automatic tail inventory; select three explicit positions")
    prompts,targets=make_prefixes(reference,candidate,max_tokens=max_tokens,
                                  positions=positions,self_concurrent=self_concurrent)
    source={"commit":matrix["commit"],"matrix_sha256":matrix_sha,"plan_sha256":plan_sha,
            "cell":cell_name,"reference_arm":reference_arm,"active_arm":active_arm,
            "reference_sha256":reference_sha,"active_sha256":active_sha,"self_concurrent":self_concurrent}
    validate_target_metadata(prompts,targets,source,ARMS)
    return {"model_fingerprint":model,"prompts":prompts,"targets":targets,"source":source}


def make_prefixes(reference,candidate,*,max_tokens=512,positions=None,self_concurrent=False):
    require(type(max_tokens) is int and 32<=max_tokens<=MAX_BATCHED_TOKENS,
            "invalid prefix token budget")
    require(isinstance(reference,dict) and isinstance(candidate,dict)
            and all(isinstance(n,str) and NAME.fullmatch(n) for n in (*reference,*candidate)),
            "invalid source request names")
    if positions:
        require(len(positions)==3 and len(set(positions))==3
                and all(isinstance(p,str) and re.fullmatch(r"[a-zA-Z0-9_-]+@[1-9][0-9]*",p)
                        for p in positions),"select exactly three distinct target positions")
    mapping=({name:"concurrent-"+name for name in ("short","math","code")}
             if self_concurrent else {name:name for name in reference})
    if positions:
        names={p.split("@",1)[0] for p in positions}
        require(names<=set(mapping),"requested source request not found")
        mapping={name:mapping[name] for name in sorted(names)}
    require(bool(mapping) and set(mapping)<=set(reference)
            and set(mapping.values())<=set(candidate),"incomplete matched source requests")
    if not self_concurrent and not positions:
        require(set(reference)==set(candidate),"source request inventory differs")
    candidates=[]
    for name,other in mapping.items():
        ids,r=prompt_values(reference[name])
        other_ids,c=prompt_values(candidate[other])
        require(ids==other_ids,"source prompt histories differ")
        for pos,(x,y) in enumerate(zip(r,c,strict=True),1):
            candidates.append((ids[:pos] if positions and f"{name}@{pos}" in positions else None,
                  {"source_request":name,"candidate_request":other,"position":pos,
                   "token_id":ids[pos],"reference_logprob":x,"candidate_logprob":y,
                   "abs_delta_nats":abs(x-y)}))
    if positions:
        indexed={f'{row["source_request"]}@{row["position"]}':(ids,row)
                 for ids,row in candidates if ids is not None}
        require(set(indexed)==set(positions),"requested source position not found")
        selected=[indexed[position] for position in positions]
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
    data=source_prefixes(a.matrix,a.matrix_sha256,a.plan,a.plan_sha256,a.cell,
                         a.reference_arm,a.active_arm,a.reference_sha256,a.active_sha256,
                         max_tokens=a.max_batched_tokens,positions=a.position,
                         self_concurrent=a.self_concurrent)
    with a.output.open("x",encoding="utf-8") as stream:
        json.dump(data,stream,indent=2,allow_nan=False)
        stream.write("\n")
    print("Private diagnostic prefix SHA-256:",digest(a.output))


if __name__=="__main__":
    main()
