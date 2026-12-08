#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Prepare private sealed C16.12 plans; never download models or start a GPU."""
import argparse
import copy
import json
import os
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from alu_deploy import ROOT,digest,require
from run_rocm_ci import checked_checkout
from run_serving_matrix import read_plan,model_fingerprint
from model_numerics import POLICY
from qualification_policy import PRECISION_CONTROLS
from qualification_runtime import save_json

MODEL_NAMES=("qwen-fp16","qwen-int4","mistral-fp16","gemma-4-31b-it")
TOPOLOGIES={"xgmi":"qr-host-clique","pcie":"qr-peer-link"}


def snapshot(root, template):
    root=Path(root).resolve(strict=True)
    require(root.is_dir(),"approved local model directory required")
    inventory={}
    for path in sorted(root.rglob("*")):
        require(not (path.is_symlink() and path.is_dir()),
                "model directory symlink unsupported")
        if path.is_file():
            inventory[path.relative_to(root).as_posix()]=digest(path)
        elif not path.is_dir():
            raise ValueError("unsupported model entry")
    require("config.json" in inventory and any(n.endswith(".safetensors") for n in inventory),
            "model must contain config and SafeTensors weights")
    return dict(template,path=str(root),files=inventory)


def plans(models,topology,baseline,gemma):
    require(topology in TOPOLOGIES and set(models)==set(MODEL_NAMES),
            "four approved models and explicit topology required")
    main=copy.deepcopy(baseline)
    main["models"]={name:models[name] for name in baseline["models"]}
    # Retain the original S01..S09 identifiers/settings. Add bounded TP2
    # FP16 capacity tests, qualification graph controls for the guard-only
    # host (which cannot use tuned profile), and TP2 Mistral invariant scope.
    index={cell["id"]:cell for cell in main["cells"]}
    for origin,name,tp,graphs in (("S01","S10e2",2,False),
                                  ("S01","S10g2",2,True),
                                  ("S01","S01g",4,True),
                                  ("S02","S02g",4,True)):
        cell=copy.deepcopy(index[origin])
        cell.update(id=name,tp=tp,graphs=graphs,profile="qualification")
        if tp==2:
            cell.update(max_len=4096,mbt=4096,gmu=.90)
        if graphs:
            cell["arms"]=["compat","active","qr-disabled","custom-ar-disabled"]
        main["cells"].append(cell)
    invariant=copy.deepcopy(index["S08e"])
    invariant.update(id="S08i",lds_head_sizes=[128],
                     arms=["compat","active","invariant-compat","invariant-active"])
    main["cells"].append(invariant)
    gem=copy.deepcopy(gemma)
    gem["models"]={"gemma-4-31b-it":models["gemma-4-31b-it"]}

    def qr(candidate):
        cells=[]
        for name,prefix,tps in (("qwen-fp16","QRF",(2,4)),
                                ("qwen-int4","QRQ",(2,4)),
                                ("mistral-fp16","QRM",(2,))):
            for tp in tps:
                for graph in (False,True):
                    constrained=name=="qwen-fp16" and tp==2
                    cells.append({"id":f"{prefix}{tp}-{'graph' if graph else 'eager'}",
                        "model":name,"tp":tp,"graphs":graph,"profile":"qualification",
                        "max_len":4096 if constrained else 8192,"gmu":.90 if constrained else .85,
                        "max_seqs":3,"mbt":4096 if constrained else 8192,
                        "arms":["compat","active","qr-reference",candidate]})
        return {"schema":1,"models":dict(main["models"]),"cells":cells}

    result={"qwen-mistral":main,"gemma":gem,"qr-topology":qr(TOPOLOGIES[topology])}
    if topology=="xgmi":
        result["qr-fenced-control"]=qr("qr-peer-link")
    return result


def campaign_tasks(topology):
    # Required scope is inventory for manual evidence review, not automatic
    # certification. A blocked or failed case remains an unresolved finding.
    ids=("stack-and-topology","clean-native-build-abi4","native-all-devices",
         "supplemental-fp16-backward","qr-eager-tp2-tp4-extended",
         "qr-serialized-graph-tp2-tp4-extended","qr-restricted-visibility-and-fault-review",
         "stock-reference","guard-only-reference-and-active","lds-fp16-reference-and-active",
         "qwen-fp16-serving","qwen-gptq-serving","qr-matched-serving",
         "qwen-fp16-exact-prefix-full-logits","qwen-gptq-exact-prefix-full-logits",
         "qr-matched-full-logits","qwen-actual-gdn-states",
         "mistral-fp16-invariance","gemma-fp16-batch-and-graph",
         "gemma-exact-prefix-full-logits","actual-route-and-graph-review",
         "startup-teardown-authentication","precision-and-override-negative-controls",
         "long-context-tuned-bounded")
    tasks={name:{"priority":"required","status":"not-tested"} for name in ids}
    for name in ("mistral-bf16-host","gemma-bf16-host","bf16-lds-host"):
        tasks[name]={"priority":"secondary-host-compatibility","status":"not-tested"}
    if topology=="xgmi":
        tasks["qr-fenced-xgmi-control"]={"priority":"optional-control","status":"not-tested"}
    tasks["tp8-and-other-hardware"]={"priority":"outside-four-gpu-scope","status":"not-tested"}
    return tasks


def main():
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--commit",required=True)
    p.add_argument("--topology",choices=sorted(TOPOLOGIES),required=True)
    p.add_argument("--qwen-fp16",type=Path,required=True)
    p.add_argument("--qwen-int4",type=Path,required=True)
    p.add_argument("--mistral",type=Path,required=True)
    p.add_argument("--gemma",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    a=p.parse_args()
    commit=checked_checkout(a.commit)
    output=a.output_dir.expanduser().resolve()
    require(not output.is_relative_to(ROOT),"private output must be outside checkout")
    baseline=json.loads((ROOT/"tests/serving_matrix.example.json").read_text())
    gemma=json.loads((ROOT/"tests/gemma_serving_matrix.example.json").read_text())
    templates={**baseline["models"],**gemma["models"]}
    paths=dict(zip(MODEL_NAMES,(a.qwen_fp16,a.qwen_int4,a.mistral,a.gemma),strict=True))
    require(len({path.resolve(strict=True) for path in paths.values()})==len(paths),
            "distinct approved model roots required")
    output.mkdir(mode=0o700,parents=True,exist_ok=False)
    models={name:snapshot(paths[name],templates[name]) for name in MODEL_NAMES}
    result={"schema":1,"commit":commit,"declared_topology":a.topology,
            "status":"planned-not-tested","numerical_policy":POLICY,
            "precision_controls":PRECISION_CONTROLS,"models":{n:model_fingerprint(m) for n,m in models.items()},
            "plans":{},"tasks":campaign_tasks(a.topology),
            "scope":"four reserved devices; topology and model semantics require actual operator verification"}
    for name,plan in plans(models,a.topology,baseline,gemma).items():
        path=output/(name+".json")
        save_json(path,plan)
        sha=digest(path)
        read_plan(path,4,sha)
        result["plans"][name]={"file":path.name,"sha256":sha,
                              "cells":[cell["id"] for cell in plan["cells"]]}
    checked_checkout(commit)
    save_json(output/"campaign.json",result)
    print("Private campaign SHA-256:",digest(output/"campaign.json"))
    for name,plan in result["plans"].items():
        print(name,plan["sha256"],len(plan["cells"]),"planned cells")


if __name__=="__main__":
    main()
