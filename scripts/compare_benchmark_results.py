#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Offline analysis of approved, matched vLLM 0.34.0 serving benchmark results.

This never launches a server or a GPU workload. The approved plan and result
inventory bind external evidence; their digests do not authenticate physical
execution, routes, or numerical correctness. Retain and review those receipts.
"""
import argparse
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from qualification_evidence import MAX_CONTROL_BYTES, NAME, SHA256, read_evidence_json
from model_numerics import require
from lds_host import HOST_COMMIT

MAX_RESULT_BYTES = 128 * 1024**2
HASH_FIELDS = ("host_wheel_sha256","engine_sha256","addon_sha256",
               "model_fingerprint","hardware_fingerprint","configuration_sha256",
               "workload_sha256","numerical_evidence_sha256")
ARMS = ("reference","candidate")
CONTEXT_FIELDS = set(HASH_FIELDS) | {"alu_commit","host_commit","host_variant","dtype",
                                     "tp","graphs","quantization","topology","profile"}
CASE_FIELDS = {"input_lens","output_len","request_rate","burstiness","max_concurrency",
               "seed","warmups"}


def valid_sha(value):
    return isinstance(value,str) and SHA256.fullmatch(value) is not None


def number(value, *, positive=False):
    require(type(value) in (int,float) and math.isfinite(value)
            and (value > 0 if positive else value >= 0),"invalid benchmark metric")
    return float(value)


def integer(value, lower, upper):
    require(type(value) is int and lower<=value<=upper,"invalid benchmark integer")
    return value


def validate_plan(plan):
    require(isinstance(plan,dict) and set(plan)=={"schema","context","case","arms","order"}
            and type(plan["schema"]) is int and plan["schema"]==1,"invalid performance plan")
    context, case, arms, order = (plan[k] for k in ("context","case","arms","order"))
    require(isinstance(context,dict) and set(context)==CONTEXT_FIELDS
            and all(valid_sha(context[k]) for k in HASH_FIELDS)
            and isinstance(context["alu_commit"],str)
            and re.fullmatch(r"[0-9a-f]{40}",context["alu_commit"])
            and context["host_commit"]==HOST_COMMIT
            and context["host_variant"] in ("stock","c16.9-rocm-compat-v1","c16.9-lds-v4")
            and context["dtype"]=="float16" and context["quantization"] in ("none","gptq")
            and type(context["tp"]) is int and context["tp"] in (1,2,4,8)
            and type(context["graphs"]) is bool and context["topology"] in ("single","xgmi","pcie")
            and context["profile"] in ("qualification","tuned")
            and (context["tp"]==1)==(context["topology"]=="single")
            and (context["host_variant"]=="stock" or context["profile"]=="qualification")
            and (context["host_variant"]!="c16.9-lds-v4" or context["quantization"]=="none"),
            "unsupported or incomplete matched benchmark context")
    require(isinstance(case,dict) and set(case)==CASE_FIELDS,"invalid workload specification")
    lengths=case["input_lens"]
    require(isinstance(lengths,list) and 1<=len(lengths)<=10000,"invalid workload inventory")
    for length in lengths:
        integer(length,1,262144)
    integer(case["output_len"],2,32768)
    require(all(length+case["output_len"]<=262144 for length in lengths),"workload context exceeds bound")
    if case["request_rate"]!="inf":
        number(case["request_rate"],positive=True)
    number(case["burstiness"],positive=True)
    integer(case["max_concurrency"],1,1024)
    integer(case["seed"],0,2**32-1)
    integer(case["warmups"],1,10000)
    require(isinstance(arms,dict) and set(arms)==set(ARMS),"invalid comparison arms")
    for arm in arms.values():
        require(isinstance(arm,dict) and set(arm)=={"label","policy_sha256"}
                and isinstance(arm["label"],str) and NAME.fullmatch(arm["label"])
                and valid_sha(arm["policy_sha256"]),"invalid arm policy identity")
    require(arms["reference"]["label"]!=arms["candidate"]["label"]
            and arms["reference"]["policy_sha256"]!=arms["candidate"]["policy_sha256"],
            "comparison requires distinct reviewed arm policies")
    require(isinstance(order,list) and 6<=len(order)<=40 and len(order)%2==0,
            "predeclare at least three paired repeats")
    for i in range(0,len(order),2):
        expected=list(ARMS if (i//2)%2==0 else reversed(ARMS))
        require(order[i:i+2]==expected,"paired run order must alternate reference/candidate and candidate/reference")
    return plan


def metric_values(values,count,*,positive=False):
    require(isinstance(values,list) and len(values)==count,"incomplete per-request metrics")
    return [number(v,positive=positive) for v in values]


def percentile(sorted_values,p):
    rank=(len(sorted_values)-1)*p/100
    low=math.floor(rank)
    high=math.ceil(rank)
    return sorted_values[low]+(sorted_values[high]-sorted_values[low])*(rank-low)


def distribution(values):
    require(bool(values),"missing latency observations")
    values=sorted(values)
    return {"count":len(values),"mean":statistics.fmean(values),"p50":percentile(values,50),
            "p95":percentile(values,95),"p99":percentile(values,99),
            "min":values[0],"max":values[-1]}


def analyze_result(value,case):
    """Recalculate the metrics from the pinned upstream save-detailed output."""
    n=len(case["input_lens"])
    require(isinstance(value,dict) and value.get("backend")=="openai"
            and value.get("endpoint_type")=="openai"
            and all(isinstance(value.get(k),str) and bool(value[k]) for k in ("model_id","tokenizer_id"))
            and type(value.get("num_prompts")) is int and value["num_prompts"]==n
            and type(value.get("completed")) is int and value["completed"]==n
            and type(value.get("failed")) is int and value["failed"]==0
            and value.get("request_rate")==case["request_rate"]
            and type(value.get("max_concurrency")) is int
            and value["max_concurrency"]==case["max_concurrency"]
            and number(value.get("burstiness"),positive=True)==case["burstiness"]
            and not any(k in value for k in ("ramp_up_strategy","rps_change_events")),
            "incomplete, failed or mismatched serving benchmark")
    if case["request_rate"]!="inf":
        number(value["request_rate"],positive=True)
    for key, expected in (("input_lens",case["input_lens"]),
                          ("output_lens",[case["output_len"]]*n)):
        values=value.get(key)
        require(isinstance(values,list) and all(type(v) is int for v in values)
                and values==expected,"actual token lengths differ from sealed workload")
    require(value.get("errors")==[""]*n,"one or more request errors")
    duration=number(value.get("duration"),positive=True)
    ttft=metric_values(value.get("ttfts"),n,positive=True)
    latency=metric_values(value.get("latencies"),n,positive=True)
    queue=metric_values(value.get("queue_times"),n)
    require(all(t<=l<=duration for t,l in zip(ttft,latency,strict=True)),"impossible request latency")
    itls=value.get("itls")
    require(isinstance(itls,list) and len(itls)==n,"missing streaming observations")
    itl=[]
    for row,l,t in zip(itls,latency,ttft,strict=True):
        require(isinstance(row,list) and len(row)<=case["output_len"]-1,"invalid streaming intervals")
        vals=[number(x) for x in row]
        require(math.fsum(vals)<=l-t+1e-6,"streaming intervals exceed request duration")
        itl.extend(vals)
    require(bool(itl) and any(x>0 for x in itl),"no measured streaming intervals")
    inp=sum(case["input_lens"])
    out=n*case["output_len"]
    for key,expected in (("total_input_tokens",inp),("total_output_tokens",out)):
        require(type(value.get(key)) is int and value[key]==expected,"inconsistent token accounting")
    rates={"request_throughput":n/duration,"output_throughput":out/duration,
           "total_token_throughput":(inp+out)/duration}
    for key,expected in rates.items():
        require(math.isclose(number(value.get(key),positive=True),expected,rel_tol=1e-8,abs_tol=1e-8),
                "inconsistent reported throughput")
    scale=lambda xs:[x*1000 for x in xs]
    metrics={"duration_s":duration,**rates,
             "ttft_ms":distribution(scale(ttft)),"e2e_ms":distribution(scale(latency)),
             "queue_ms":distribution(scale(queue)),
             "tpot_ms":distribution(scale([(l-t)/(case["output_len"]-1)
                                           for t,l in zip(ttft,latency,strict=True)])),
             "stream_interval_ms":distribution(scale(itl))}
    return metrics,(value["model_id"],value["tokenizer_id"])


def scalar_metrics(metrics):
    out={k:v for k,v in metrics.items() if type(v) in (int,float)}
    for key,value in metrics.items():
        if isinstance(value,dict):
            for q in ("p50","p95","p99"):
                out[key+"_"+q]=value[q]
    return out


def compare(plan_path,plan_sha,inventory_path,inventory_sha):
    require(valid_sha(plan_sha) and valid_sha(inventory_sha),"independently approved SHA-256 values required")
    plan=validate_plan(read_evidence_json(plan_path,MAX_CONTROL_BYTES,sha256=plan_sha,label="performance plan"))
    inventory=read_evidence_json(inventory_path,MAX_CONTROL_BYTES,sha256=inventory_sha,label="performance inventory")
    require(isinstance(inventory,dict) and set(inventory)=={"schema","plan_sha256","runs"}
            and type(inventory["schema"]) is int and inventory["schema"]==1
            and inventory["plan_sha256"]==plan_sha and isinstance(inventory["runs"],list)
            and len(inventory["runs"])==len(plan["order"]),"incomplete or mismatched performance inventory")
    rows=[]
    model_identity=None
    for i,(arm,item) in enumerate(zip(plan["order"],inventory["runs"],strict=True),1):
        run_id=f"run-{i:02d}"
        require(isinstance(item,dict) and set(item)=={"id","arm","result_sha256","review_receipt_sha256"}
                and item["id"]==run_id and item["arm"]==arm
                and valid_sha(item["result_sha256"]) and valid_sha(item["review_receipt_sha256"]),
                "invalid or reordered performance receipt")
        raw=read_evidence_json(Path(inventory_path).parent/(run_id+".json"),MAX_RESULT_BYTES,
                               sha256=item["result_sha256"],label="benchmark result")
        metrics,identity=analyze_result(raw,plan["case"])
        require(model_identity is None or identity==model_identity,"model or tokenizer changed between runs")
        model_identity=identity
        rows.append({"id":run_id,"arm":arm,"result_sha256":item["result_sha256"],
                     "review_receipt_sha256":item["review_receipt_sha256"],"metrics":metrics})
    require(len({r["result_sha256"] for r in rows})==len(rows),"benchmark result reused across repeats")
    pairs=[]
    for i in range(0,len(rows),2):
        pair={r["arm"]:r for r in rows[i:i+2]}
        a,b=(scalar_metrics(pair[k]["metrics"]) for k in ARMS)
        # Ratios use the candidate/reference convention for every metric.
        # Zero-valued reference observations have no defined ratio.
        ratios={key:(b[key]/a[key] if a[key]>0 else None) for key in a}
        pairs.append({"reference":pair["reference"]["id"],"candidate":pair["candidate"]["id"],"ratios":ratios})
    summary={}
    for key in pairs[0]["ratios"]:
        values=[p["ratios"][key] for p in pairs if p["ratios"][key] is not None]
        summary[key]={"defined_pairs":len(values),"median":statistics.median(values) if values else None,
                      "min":min(values) if values else None,"max":max(values) if values else None}
    return {"schema":1,"status":"analysis-only","plan_sha256":plan_sha,"inventory_sha256":inventory_sha,
            "arms":plan["arms"],"runs":rows,"pairs":pairs,"candidate_over_reference":summary,
            "scope":"matched approved JSON analysis only; physical routing, workload, numerical, health and release evidence require independent review"}


def main():
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("plan","inventory"):
        parser.add_argument("--"+name,type=Path,required=True)
        parser.add_argument("--"+name+"-sha256",required=True)
    parser.add_argument("--report",type=Path,required=True)
    a=parser.parse_args()
    result=compare(a.plan,a.plan_sha256,a.inventory,a.inventory_sha256)
    with a.report.open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
    print("Matched benchmark analysis complete; no physical or release qualification implied.")


if __name__=="__main__":
    main()
