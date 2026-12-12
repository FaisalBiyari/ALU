#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""C16.4 bounded offline full-vocabulary raw-logit comparisons.

No server, host-file edits, arbitrary model code, or profiler. Eager only.
The supported host must actually return all vocabulary entries in raw_logits
mode. Missing data fails. This is not a full-model recurrent-state dump.
"""
import argparse
import json
import math
import os
from pathlib import Path
import re
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alu_deploy import ROOT, check_target, digest, require, require_isolated_runner
from run_rocm_ci import checked_checkout, qualification_env
from run_gpu_qualification import worker_environment, MASKS
from qualification_runtime import (private_caches, require_idle, run_qualified_worker,
                                   save_json, log_evidence)
from run_serving_matrix import (ARMS, CORPUS, SEED, exact_ids, model_fingerprint,
                                read_plan, verify_model, tokenize_corpus, arm_controls)
from qualification_policy import QR_ROUTES, QR_CANDIDATES, qr_route_evidence, PRECISION_CONTROLS
from model_numerics import POLICY, full_logit_metrics, log_softmax
from capture_probe import validate_schedule
from logit_memory import (DEFAULT_BATCHED_TOKENS, memory_envelope, idle_baseline,
                          wait_memory_release, host_fingerprint, fingerprint)

MAX_VOCAB = 300000
DECODE_STEPS = 2
NAMES = ("short", "math", "code")
MAX_CAPTURE_BYTES = 192 * 1024**2
MAX_CONTROL_BYTES = 4 * 1024**2


def extract_vector(entries, vocab):
    """Reject partial top-k dictionaries, wrong IDs and nonfinite logits."""
    require(type(vocab) is int and 1 < vocab <= MAX_VOCAB, "invalid bounded vocabulary")
    require(isinstance(entries, dict) and len(entries) == vocab,
            "incomplete full-vocabulary response")
    row = [None] * vocab
    for token, item in entries.items():
        require(type(token) is int and 0 <= token < vocab, "invalid vocabulary token ID")
        value = getattr(item, "logprob", None)
        require(type(value) in (int, float) and math.isfinite(value),
                "nonfinite or missing raw logit")
        row[token] = float(value)
    require(all(value is not None for value in row), "incomplete full-vocabulary IDs")
    return row


def extract_output(output, prompt, vocab):
    require(list(output.prompt_token_ids) == prompt and output.finished is True
            and len(output.outputs) == 1, "offline prompt identity or completion mismatch")
    choice = output.outputs[0]
    ids = exact_ids(list(choice.token_ids))
    require(len(ids) == DECODE_STEPS and choice.finish_reason == "length"
            and len(choice.logprobs) == DECODE_STEPS and all(i < vocab for i in ids),
            "offline generation incomplete")
    return {"prompt_ids": prompt, "token_ids": ids,
            "raw_logits": [extract_vector(row, vocab) for row in choice.logprobs]}


def validate_prompts(prompts, max_len):
    require(isinstance(prompts, dict) and len(prompts) == 3,
            "exactly three named diagnostic prefixes required")
    for name, ids in prompts.items():
        require(isinstance(name, str) and re.fullmatch(r"[a-zA-Z0-9_-]+", name),
                "invalid diagnostic prefix name")
        exact_ids(ids)
        require(len(ids) <= min(8190, max_len-DECODE_STEPS), "diagnostic prefix too long")
    require(len({tuple(ids) for ids in prompts.values()}) == 3, "distinct prefixes required")
    return prompts


def compare_output(reference, active, *, strict=False):
    require(reference["prompt_ids"] == active["prompt_ids"], "unaligned full-logit prompt")
    rids, aids = exact_ids(reference["token_ids"]), exact_ids(active["token_ids"])
    require(len(rids) == len(aids) == DECODE_STEPS
            and len(reference["raw_logits"]) == len(active["raw_logits"]) == DECODE_STEPS,
            "incomplete decode steps")
    rows, reasons = [], []
    for i, (a,b) in enumerate(zip(reference["raw_logits"],active["raw_logits"],strict=True)):
        if rids[:i] != aids[:i]:
            rows.append({"step": i, "status": "not-aligned", "reason": "earlier token divergence"})
            reasons.append(f"step {i}: earlier token divergence")
            continue
        result = full_logit_metrics(a,b,strict=strict)
        rows.append({"step": i, **result})
        if result["status"] != "passed":
            reasons.append(f"step {i}: " + "; ".join(result["reasons"]))
        if rids[i] != aids[i]:
            reasons.append(f"step {i}: generated token divergence")
    return {"status": "failed" if reasons else "passed", "reasons": reasons, "steps": rows}


def compare_inventory(reference, active, *, strict=False):
    require(set(reference) == set(active) and bool(reference), "offline inventory mismatch")
    rows = {name: compare_output(reference[name], active[name],strict=strict)
            for name in sorted(reference)}
    return {"status": "passed" if all(x["status"] == "passed" for x in rows.values()) else "failed",
            "comparisons": rows}


def worker(config_path, result_path):
    require(os.getenv("ALU_C16_LOGITS_WORKER") == "1" and sys.flags.isolated
            and not sys.flags.optimize, "use isolated offline qualification controller")
    cfg = json.loads(Path(config_path).read_text())
    prompts = validate_prompts(cfg["prompts"], cfg["cell"]["max_len"])
    model, cell, arm = cfg["model"], cfg["cell"], cfg["arm"]
    envelope = cfg["envelope"]
    requested_controls = dict(PRECISION_CONTROLS, **arm_controls(cell, arm))
    require(arm in cell["arms"] and all(os.getenv(k) == v for k,v in requested_controls.items()),
            "worker environment differs from sealed arm or precision policy")
    require(fingerprint(cfg["context"]) == cfg["context_sha256"]
            and cfg["context"]["prompts"] == prompts
            and cfg["context"]["cell"] == cell
            and cfg["context"]["envelope"] == envelope,
            "worker capture context mismatch")
    # Set startup policy before importing the host or loading plugins.
    # Explicit bounded eager diagnostic; same precision and TP as the
    # approved serving cell. Do not claim tuned/graph equivalence here.
    dtype = cell.get("dtype", "float16")
    if dtype == "bfloat16":
        os.environ.update(ALU_ALLOW_BF16_FP16_ATTENTION="0", ALU_DISABLE_TRITON_PIN="1",
                          VLLM_TRITON_FORCE_FIRST_CONFIG="0")
    lds_dtype = os.getenv("ALU_LDS_DTYPE")
    if lds_dtype:
        require(lds_dtype == dtype and os.getenv("ALU_CI_ISOLATED_RUNNER") == "1",
                "LDS precision or isolation mismatch")
        os.environ.update(ALU_DISABLE_BACKEND="1", ALU_DISABLE_TRITON_PIN="1",
                          VLLM_TRITON_FORCE_FIRST_CONFIG="0")
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    kwargs = dict(model=model["path"], load_format="safetensors",
                  trust_remote_code=False, dtype=dtype, kv_cache_dtype="auto" if dtype == "bfloat16" else "float16",
                  tensor_parallel_size=cell["tp"],
                  gpu_memory_utilization=envelope["gpu_memory_utilization"],
                  max_model_len=envelope["max_model_len"], max_num_seqs=envelope["max_num_seqs"],
                  max_num_batched_tokens=envelope["max_num_batched_tokens"],
                  enable_extensible_kv_cache=False, enforce_eager=True,
                  enable_prefix_caching=False, seed=SEED,
                  disable_custom_all_reduce=(bool(lds_dtype) or dtype == "bfloat16" or arm in ("compat", "custom-ar-disabled",
                                                      "invariant-compat", "invariant-active")),
                  logprobs_mode="raw_logits", max_logprobs=-1)
    if arm in QR_ROUTES:
        kwargs["disable_custom_all_reduce"] = True
    observe=cfg["context"]["observe_schedule"]
    if observe:
        kwargs["worker_extension_cls"]="capture_probe.QualificationCaptureExtension"
    if lds_dtype:
        kwargs["attention_backend"] = "TRITON_ATTN"
    if model["int4"]:
        kwargs["quantization"] = "gptq"
    if model["language_model_only"]:
        kwargs.update(language_model_only=True, skip_mm_profiling=True)
    # Pre-check vocabulary from the local config before allocating unbounded
    # full-vocabulary output. Verify the loaded model's effective config too.
    raw = bounded_json((Path(model["path"]) / "config.json").resolve(strict=True),MAX_CONTROL_BYTES)
    vocab = raw.get("text_config", raw).get("vocab_size")
    require(type(vocab) is int and 1 < vocab <= MAX_VOCAB, "model vocabulary exceeds diagnostic bound")
    require(vocab == envelope["vocab"] and all(i < vocab for ids in prompts.values() for i in ids),
            "prompt token or model vocabulary outside envelope")
    report = {"status": "running", "arm": arm, "vocab": vocab, "config": kwargs,
              "context_sha256": cfg["context_sha256"], "observed_startup_controls": requested_controls,
              "model_fingerprint": model_fingerprint(model), "requests": {}, "schedule": {}}
    save_json(result_path, report)
    try:
        llm = LLM(**kwargs)
        actual = llm.model_config
        require(str(actual.dtype) == "torch." + dtype, "host changed requested model dtype")
        report["resolved_model_dtype"] = str(actual.dtype)
        require(actual.logprobs_mode == "raw_logits" and actual.max_logprobs == -1
                and actual.get_vocab_size() == vocab and actual.enforce_eager is True,
                "host did not honor full raw-logit eager contract")
        actual_config = llm.llm_engine.vllm_config
        scheduler, cache = actual_config.scheduler_config, actual_config.cache_config
        require(actual.max_model_len == envelope["max_model_len"]
                and scheduler.max_num_seqs == envelope["max_num_seqs"]
                and scheduler.max_num_batched_tokens == envelope["max_num_batched_tokens"]
                and not cache.enable_prefix_caching and not cache.enable_extensible_kv_cache
                and cache.cache_dtype == kwargs["kv_cache_dtype"]
                and cache.resolved_gpu_memory_utilization == envelope["gpu_memory_utilization"]
                and actual_config.parallel_config.tensor_parallel_size == cell["tp"],
                "host changed bounded diagnostic scheduler/cache/TP contract")
        report["resolved_envelope"] = {
            "max_model_len": actual.max_model_len, "max_num_seqs": scheduler.max_num_seqs,
            "max_num_batched_tokens": scheduler.max_num_batched_tokens,
            "cache_dtype": cache.cache_dtype, "enable_prefix_caching": cache.enable_prefix_caching,
            "enable_extensible_kv_cache": cache.enable_extensible_kv_cache,
            "tp": actual_config.parallel_config.tensor_parallel_size}
        params = SamplingParams(temperature=0, seed=SEED, max_tokens=DECODE_STEPS,
                                ignore_eos=True, detokenize=False, logprobs=-1)
        if observe:
            capture_root=Path(result_path).parent/"probe"
            capture_root.mkdir(mode=0o700)
            source_sha=digest(ROOT/"scripts/capture_probe.py")
            require(source_sha==cfg["context"]["probe_sha256"],"diagnostic probe source drift")
            layers=cfg["context"]["gdn_layers"]
            installed=llm.collective_rpc("alu_capture_install",timeout=120,
                                         args=(str(capture_root),source_sha,cell["tp"],layers))
            require(len(installed)==cell["tp"] and
                    {r["rank"] for r in installed}==set(range(cell["tp"]))
                    and all(r["source_sha256"]==source_sha and r["layers"]==layers for r in installed),
                    "capture extension not installed on every rank")
            report["probe_install"]=installed
        def run(names, prefix):
            label=prefix+names[0] if len(names)==1 else prefix.rstrip("/")
            selected={n:prompts[n] for n in names}
            if observe:
                ranks=llm.collective_rpc("alu_capture_begin",timeout=120,args=(label,selected))
                require(len(ranks)==cell["tp"] and set(ranks)==set(range(cell["tp"])),
                        "capture begin did not reach every rank")
            results = llm.generate([TokensPrompt(prompt_token_ids=prompts[n]) for n in names],
                                   params, use_tqdm=False)
            require(len(results) == len(names), "offline request count mismatch")
            rows={}
            for name, output in zip(names,results,strict=True):
                rows[name]=extract_output(output,prompts[name],vocab)
                report["requests"][prefix+name]=rows[name]
            if observe:
                evidence=llm.collective_rpc("alu_capture_finish",timeout=120)
                report["schedule"][label]=validate_schedule(evidence,label,selected,rows,cell["tp"])
            save_json(result_path,report)
        names = sorted(prompts)
        for name in names:
            run([name], "singleton/")
        run(names, "batch/")
        run(list(reversed(names)), "reverse/")
        run([names[0]], "repeat/")
        if observe:
            report["probe_manifests"]=llm.collective_rpc("alu_capture_close",timeout=120)
        # Exit the process normally; the controller requires all descendants
        # and GPU clients to disappear before another arm may start.
        report["status"] = "captured"
    except BaseException as exc:
        report.update(status="failed", error=type(exc).__name__ + ": " + str(exc))
        raise
    finally:
        save_json(result_path,report)


def validate_capture(value, arm, prompts, fingerprint, *, context=None):
    require(value["status"] == "captured" and value["arm"] == arm
            and value["model_fingerprint"] == fingerprint
            and value["config"]["logprobs_mode"] == "raw_logits"
            and value["config"]["max_logprobs"] == -1 and value["config"]["enforce_eager"] is True,
            "missing or mismatched offline evidence")
    vocab = value["vocab"]
    require(type(vocab) is int and 1 < vocab <= MAX_VOCAB, "invalid evidence vocabulary")
    if context is not None:
        from logit_memory import fingerprint as context_digest
        envelope = context["envelope"]
        require(value.get("context_sha256") == context_digest(context)
                and vocab == envelope["vocab"]
                and value.get("resolved_model_dtype") == "torch." + context["cell"].get("dtype","float16"),
                "capture context, vocabulary or resolved precision differs")
        # Historical C16.10 receipts remain readable; C16.12 receipts bind
        # the exact startup policy and cannot be substituted for older captures.
        if "precision_controls" in context:
            require(context["precision_controls"] == PRECISION_CONTROLS and
                    value.get("observed_startup_controls") == dict(PRECISION_CONTROLS, **arm_controls(context["cell"],arm)),
                    "capture startup precision or route controls differ")
        expected = {k:envelope[k] for k in ("max_model_len","max_num_seqs","max_num_batched_tokens")}
        expected.update(tp=context["cell"]["tp"],
                        cache_dtype="auto" if context["cell"].get("dtype")=="bfloat16" else "float16",
                        enable_prefix_caching=False,enable_extensible_kv_cache=False)
        require(value.get("resolved_envelope")==expected
                and value["config"]["gpu_memory_utilization"]==envelope["gpu_memory_utilization"],
                "resolved capture envelope differs")
    names = sorted(prompts)
    expected = {prefix+n for prefix in ("singleton/","batch/","reverse/") for n in names}
    expected.add("repeat/"+names[0])
    requests = value["requests"]
    require(set(requests) == expected, "incomplete offline evidence inventory")
    for name,row in requests.items():
        require(row["prompt_ids"] == prompts[name.split("/",1)[1]]
                and len(row["raw_logits"]) == DECODE_STEPS
                and all(len(x) == vocab for x in row["raw_logits"])
                and len(exact_ids(row["token_ids"])) == DECODE_STEPS
                and all(i < vocab for i in row["token_ids"]), "malformed offline evidence")
        for vector in row["raw_logits"]:
            require(all(type(x) in (int,float) and math.isfinite(x) for x in vector),
                    "nonfinite offline evidence")
    if context is not None:
        validate_probe_schedule(value,context,requests)
    return requests


def validate_probe_schedule(value,context,requests):
    if not context["observe_schedule"]:
        require(not value.get("schedule") and "probe_install" not in value
                and "probe_manifests" not in value and not context["gdn_layers"],
                "unexpected probe in uninstrumented capture")
        return {"actual_batching":"manual-review-required","reverse_submission_changed_actual_order":None}
    prompts, tp = context["prompts"],context["cell"]["tp"]
    names=sorted(prompts)
    expected={**{"singleton/"+n:[n] for n in names},"batch":names,"reverse":list(reversed(names)),
              "repeat/"+names[0]:[names[0]]}
    require(set(value["schedule"])==set(expected),"missing actual scheduler probe inventory")
    for label, selected in expected.items():
        prefix=label.split("/")[0]+"/"
        validate_schedule(value["schedule"][label],label,{n:prompts[n] for n in selected},
                          {n:requests[prefix+n] for n in selected},tp)
    installs=value["probe_install"]
    require(len(installs)==tp and {r["rank"] for r in installs}==set(range(tp))
            and all(r["source_sha256"]==context["probe_sha256"] and
                    r["layers"]==context["gdn_layers"] for r in installs),
            "missing or mismatched probe install evidence")
    return {"actual_batching":"verified-on-all-ranks",
            "reverse_submission_changed_actual_order":
                any([r["name"] for r in value["schedule"]["batch"][0]["batches"][i]] !=
                    [r["name"] for r in value["schedule"]["reverse"][0]["batches"][i]]
                    for i in range(DECODE_STEPS))}


def self_compare(requests, prompts, arm):
    strict = arm in ("invariant-active", "invariant-compat")
    return {other: compare_output(requests["singleton/"+name], requests[other], strict=strict)
            for name in sorted(prompts) for prefix in ("batch/","reverse/","repeat/")
            if (other := prefix+name) in requests}


def bounded_json(path, limit):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), "missing or redirected capture file")
    with path.open("rb") as stream:
        raw = stream.read(limit+1)
    require(len(raw)<=limit, "capture file exceeds diagnostic bound")
    return json.loads(raw)


def capture_route_evidence(log, context, arm):
    """Apply the same route checks at capture time and CPU receipt review.

    These log observations establish the reported launch policy/submission,
    not device completion, graph replay or whole-model qualification.
    """
    from lds_host import VARIANT, route_evidence
    from rocm_host import GUARD_VARIANT, invariant_gemm_evidence

    cell = context["cell"]
    host = context["verified_host"]
    dtype = context.get("lds_dtype")
    guard = context.get("rocm_host_compat", False)
    variant = host.get("variant")
    require(arm in cell["arms"] and not (dtype and guard),
            "invalid capture host variant or arm")
    # Do not let a receipt reinterpret a verified patched host as stock or
    # substitute the guard-only build for the LDS launch policy.
    require((variant == VARIANT) == bool(dtype)
            and (variant == GUARD_VARIANT) == bool(guard),
            "capture host variant differs from requested compatibility policy")
    evidence = {}
    if dtype:
        require(dtype == cell.get("dtype", "float16")
                and host.get("lds_dtype") == dtype
                and host.get("import_origin_verified") is True,
                "missing verified LDS capture identity")
        require(arm not in QR_ROUTES, "LDS and QR qualification routes are separate")
        invariant = arm in ("invariant-compat", "invariant-active")
        evidence["lds_launch_policy_evidence"] = route_evidence(
            log, dtype, tp=cell["tp"], heads=cell.get("lds_head_sizes"),
            invariant=invariant)
        if invariant:
            evidence["invariant_gemm_evidence"] = invariant_gemm_evidence(log, cell["tp"])
    elif guard:
        require(host.get("import_origin_verified") is True
                and host.get("lds_dtype") is None,
                "missing verified guard-only capture identity")
    if arm in QR_ROUTES:
        evidence["qr_route_evidence"] = qr_route_evidence(log, cell, arm)
    return evidence


def load_receipt(path, sha256):
    path=Path(path)
    require(re.fullmatch(r"[0-9a-f]{64}",sha256) and digest(path)==sha256,
            "approved capture receipt SHA-256 mismatch")
    receipt=bounded_json(path,MAX_CONTROL_BYTES)
    require(set(receipt)=={"schema","arm","context","context_sha256","files"}
            and receipt["schema"]==2 and receipt["context_sha256"]==fingerprint(receipt["context"]),
            "invalid capture receipt")
    context=receipt["context"]
    require(context["policy"]==POLICY and receipt["arm"] in context["cell"]["arms"]
            and isinstance(context["host_wheel_sha256"],str)
            and re.fullmatch(r"[0-9a-f]{64}",context["host_wheel_sha256"])
            and context["verified_host"]["wheel_sha256"]==context["host_wheel_sha256"]
            and type(context["observe_schedule"]) is bool, "capture receipt policy or provenance differs")
    required={"result.json","release.json","worker.log","ipc.json"}
    require(set(receipt["files"])==required,"incomplete capture receipt file inventory")
    for name, sha in receipt["files"].items():
        file=path.parent/name
        require(file.is_file() and not file.is_symlink() and re.fullmatch(r"[0-9a-f]{64}",sha)
                and digest(file)==sha, "capture evidence digest mismatch: "+name)
    release=bounded_json(path.parent/"release.json",MAX_CONTROL_BYTES)
    ipc=bounded_json(path.parent/"ipc.json",MAX_CONTROL_BYTES)
    from logit_memory import DRAIN_SLOP, memory_within, validate_memory_inventory
    tp = context["cell"]["tp"]
    expected_gpus = context.get("expected_gpus")
    require(type(tp) is int and 1 <= tp <= 8
            and (expected_gpus is None or
                 (type(expected_gpus) is int and tp <= expected_gpus <= 8)),
            "invalid sealed GPU reservation")
    # Historical receipts lack the explicit reservation count. Even those
    # must contain a valid inventory covering at least the requested TP.
    validate_memory_inventory(release["baseline"], minimum_devices=tp,
                              expected_devices=expected_gpus)
    require(release["status"]=="passed" and type(release["stable_samples"]) is int
            and release["stable_samples"]>=3
            and release.get("tolerance_bytes", DRAIN_SLOP)==DRAIN_SLOP
            and memory_within(release["baseline"],release["last"])
            and type(ipc["worker_exit_code"]) is int and ipc["worker_exit_code"]==0
            and ipc["idle_after"]=="passed", "capture worker cleanup not verified")
    value=bounded_json(path.parent/"result.json",MAX_CAPTURE_BYTES)
    requests=validate_capture(value,receipt["arm"],context["prompts"],
                              context["model_fingerprint"],context=context)
    inventory=state_inventory(path.parent,value,context)
    schedule=validate_probe_schedule(value,context,requests)
    schedule.update(capture_route_evidence(path.parent/"worker.log",context,receipt["arm"]))
    return receipt,requests,inventory,schedule


def state_inventory(folder,value,context):
    if not context["observe_schedule"]:
        require(not (folder/"probe").exists(),"unexpected probe directory")
        return {"captures":{},"coverage":{},"bytes":0,"layers":[]}
    from captured_state import load_inventory
    return load_inventory(folder/"probe",value,context)


def targeted_metrics(reference, active, targets):
    rows={}
    for name,target in targets.items():
        token=target["token_id"]
        for prefix in ("singleton/","batch/","reverse/","repeat/"):
            key=prefix+name
            if key not in reference:
                continue
            r,a=reference[key]["raw_logits"][0],active[key]["raw_logits"][0]
            require(0<=token<len(r)==len(a),"target token outside captured vocabulary")
            rp,ap=log_softmax(r)[token],log_softmax(a)[token]
            rank=lambda row:1+sum(x>row[token] or (x==row[token] and i<token)
                                  for i,x in enumerate(row))
            rows[key]={"source":target,"token_id":token,"reference_logprob":rp,
                       "active_logprob":ap,"abs_delta_nats":abs(rp-ap),
                       "reference_raw_logit":r[token],"active_raw_logit":a[token],
                       "reference_rank":rank(r),"active_rank":rank(a)}
    return rows


def compare_receipts(reference,reference_sha,active,active_sha):
    r,rr,rs,r_schedule=load_receipt(reference,reference_sha)
    a,ar,astate,a_schedule=load_receipt(active,active_sha)
    require(r["context"]==a["context"],"capture contexts differ: host/stack/model/plan/precision/budget/prompts")
    strict=r["arm"]=="invariant-compat"
    require((strict and a["arm"]=="invariant-active")
            or (r["arm"]=="compat" and a["arm"] not in ("compat","invariant-compat","invariant-active"))
            or (r["arm"]=="qr-reference" and a["arm"] in QR_CANDIDATES),
            "not an approved reference/candidate pair")
    comparisons=compare_inventory(rr,ar,strict=strict)
    self_results={name:self_compare(rows,r["context"]["prompts"],name)
                  for name,rows in ((r["arm"],rr),(a["arm"],ar))}
    from captured_state import compare_inventories
    state=compare_inventories(rs,astate,strict=strict)
    passed=comparisons["status"]=="passed" and all(x["status"]=="passed"
              for rows in self_results.values() for x in rows.values()) and state["status"] in (
                  "bounded-state-gates-passed","not-requested")
    return {"schema":2,"status":"bounded-eager-full-logit-pair-passed" if passed else "failed",
            "policy":POLICY,"context_sha256":r["context_sha256"],
            "receipts":{"reference":reference_sha,"active":active_sha},
            "arms":[r["arm"],a["arm"]],"pair":comparisons,"self_comparisons":self_results,
            "state":state,"actual_schedule":{"reference":r_schedule,"active":a_schedule},
            "targeted_token_diagnostics":targeted_metrics(rr,ar,r["context"].get("targets",{})),
            "scope":"one sealed eager pair; schedule/state evidence only if separately instrumented; no graph or performance qualification"}


def compare_only(argv):
    os.umask(0o077)
    p=argparse.ArgumentParser(description="Compare two independently sealed offline captures (CPU only)")
    for name in ("reference","active"):
        p.add_argument("--"+name,type=Path,required=True)
        p.add_argument("--"+name+"-sha256",required=True)
    p.add_argument("--report",type=Path,required=True)
    a=p.parse_args(argv)
    require(not a.report.exists(),"comparison report already exists")
    try:
        result=compare_receipts(a.reference,a.reference_sha256,a.active,a.active_sha256)
    except Exception as exc:
        result={"status":"failed","error":type(exc).__name__+": "+str(exc)}
    with a.report.open("x",encoding="utf-8") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write("\n")
    return 0 if result["status"]=="bounded-eager-full-logit-pair-passed" else 1


def controller():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--commit",required=True)
    p.add_argument("--plan",type=Path,required=True)
    p.add_argument("--plan-sha256",required=True)
    p.add_argument("--cell",required=True,help="one eager qualification-profile cell")
    p.add_argument("--arm",action="append",default=[],help="extra control from serving plan (repeatable)")
    p.add_argument("--capture-arm",choices=sorted(ARMS),
                   help="capture exactly one approved arm; compare sealed receipts independently")
    p.add_argument("--capture-max-batched-tokens",type=int,default=DEFAULT_BATCHED_TOKENS)
    p.add_argument("--capture-gmu",type=float,help="explicit diagnostic GPU utilization, no greater than computed cap")
    p.add_argument("--observe-schedule",action="store_true",help="separate eager scheduler probe; not a production baseline")
    p.add_argument("--gdn-layer",type=int,action="append",default=[],
                   help="capture actual GDN cache states for one or two layer indices")
    p.add_argument("--prompt-file",type=Path,help="private JSON with model_fingerprint and three prompt ID lists")
    p.add_argument("--prompt-sha256")
    p.add_argument("--engine",type=Path,required=True)
    p.add_argument("--engine-sha256",required=True)
    p.add_argument("--addon",type=Path,required=True)
    p.add_argument("--addon-sha256",required=True)
    p.add_argument("--expected-gpus",type=int,required=True)
    p.add_argument("--host-wheel",type=Path)
    p.add_argument("--host-wheel-sha256")
    from lds_host import add_lds_options
    add_lds_options(p)
    p.add_argument("--rocm-host-compat", action="store_true")
    p.add_argument("--allow-hsa-override",action="store_true")
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--timeout",type=int,default=1800)
    a = p.parse_args()
    require_isolated_runner()
    check_target()
    prepared_env = qualification_env()
    commit = checked_checkout(a.commit)
    require(1 <= a.expected_gpus <= 8 and 60 <= a.timeout <= 3600,"invalid bounded execution options")
    for sha in (a.plan_sha256,a.engine_sha256,a.addon_sha256):
        require(re.fullmatch(r"[0-9a-f]{64}",sha),"trusted lowercase SHA-256 required")
    plan = read_plan(a.plan,a.expected_gpus,a.plan_sha256)
    cells = [c for c in plan["cells"] if c["id"] == a.cell]
    require(len(cells)==1,"unknown diagnostic cell")
    cell = cells[0]
    require(cell["profile"] == "qualification" and not cell["graphs"]
            and cell["max_len"] <= 8192 and cell["tp"] <= a.expected_gpus,
            "offline diagnostic requires bounded eager qualification cell and reserved TP")
    require(a.host_wheel and a.host_wheel_sha256,
            "full-logit capture requires approved host wheel and SHA-256")
    if a.host_wheel:
        require(re.fullmatch(r"[0-9a-f]{64}",a.host_wheel_sha256),"trusted host SHA-256 required")
    if a.rocm_host_compat:
        require(a.host_wheel and not a.lds_dtype, "guard-only host requires its approved wheel")
    if a.lds_dtype:
        from lds_host import validate_lds_cells
        require(a.host_wheel, "LDS compatibility requires verified host wheel")
        validate_lds_cells(a.lds_dtype, [cell], plan["models"])
    require(not (a.capture_arm and a.arm), "single capture and extra arms are mutually exclusive")
    require(not a.capture_arm or a.capture_gmu is not None,
            "independent captures require explicit common --capture-gmu")
    arms = [a.capture_arm] if a.capture_arm else ["compat","active",*a.arm]
    require(len(arms)==len(set(arms)) and set(arms)<=set(cell["arms"])
            and (a.capture_arm or ("invariant-active" in arms)==("invariant-compat" in arms)),
            "arms must be unique, approved in cell, and invariant comparisons paired")
    require(a.capture_arm or not QR_CANDIDATES.intersection(arms) or "qr-reference" in arms,
            "multi-arm QR capture requires its matched qr-reference")
    model = plan["models"][cell["model"]]
    require(len(a.gdn_layer)<=2 and len(a.gdn_layer)==len(set(a.gdn_layer))
            and all(n>=0 for n in a.gdn_layer),"choose at most two distinct nonnegative GDN layer indices")
    require(not a.gdn_layer or cell.get("dtype","float16")=="float16",
            "initial GDN capture scope is FP16 compute (including GPTQ)")
    output = a.output_dir.expanduser().resolve()
    require(not output.is_relative_to(ROOT),"outputs must be outside checkout")
    output.mkdir(mode=0o700,parents=True,exist_ok=False)
    env = worker_environment(prepared_env,allow_override=a.allow_hsa_override)
    report = {"schema":2,"commit":commit,"plan_sha256":a.plan_sha256,
              "cell":cell,"model_fingerprint":model_fingerprint(model),"policy":POLICY,
              "lds_dtype":a.lds_dtype,"rocm_host_compat":a.rocm_host_compat,
              "host_wheel_sha256":a.host_wheel_sha256,
              "wheels":{"engine":a.engine_sha256,"addon":a.addon_sha256},
              "gpu_masks":{k:env[k] for k in sorted(MASKS) if k in env},
              "hsa_overrides":{k:v for k,v in env.items() if k.startswith("HSA_OVERRIDE_GFX_VERSION")},
              "arms":{name:{"status":"not-tested"} for name in arms},"status":"running",
              "capture_arm":a.capture_arm,
              "unqualified":["model recurrent state","actual kernel routes","graph execution",
                             "long-context maximum","performance"]}
    summary = output/"full-logits.json"
    save_json(summary,report)
    try:
        require_idle()
        pre = output/"preflight"
        pre.mkdir(mode=0o700)
        argv = [sys.executable,"-I",str(ROOT/"scripts/gpu_qualification_preflight.py"),
                "--engine",str(a.engine.resolve()),"--engine-sha256",a.engine_sha256,
                "--addon",str(a.addon.resolve()),"--addon-sha256",a.addon_sha256,
                "--expected-gpus",str(a.expected_gpus),"--report",str(pre/"result.json")]
        if a.allow_hsa_override:
            argv.append("--allow-hsa-override")
        if a.host_wheel:
            argv += ["--host-wheel",str(a.host_wheel.resolve()),"--host-wheel-sha256",a.host_wheel_sha256]
        if a.lds_dtype:
            from lds_host import lds_flag
            argv.append(lds_flag(a.lds_dtype))
        if a.rocm_host_compat:
            argv.append("--rocm-host-compat")
        require(run_qualified_worker(argv,env=private_caches(env,pre),directory=pre,
                                     log=pre/"preflight.log",timeout=900)==0,
                "offline preflight failed")
        require_idle()
        hardware = json.loads((pre/"result.json").read_text())
        require(hardware["status"]=="passed" and len(hardware["native_abi"])==10
                and len(hardware["devices"])==a.expected_gpus
                and all(hardware["peer_access"][i][j] for i in range(cell["tp"])
                        for j in range(cell["tp"])),"incomplete preflight or peer clique")
        report["verified_host"] = hardware.get("verified_host")
        require(report["verified_host"] and report["verified_host"]["wheel_sha256"]==a.host_wheel_sha256,
                "missing or mismatched host wheel evidence")
        if a.lds_dtype:
            from lds_host import VARIANT
            require(report["verified_host"] and report["verified_host"]["variant"]==VARIANT
                    and report["verified_host"]["lds_dtype"]==a.lds_dtype
                    and report["verified_host"]["wheel_sha256"]==a.host_wheel_sha256
                    and report["verified_host"].get("import_origin_verified") is True,
                    "missing or mismatched LDS host evidence")
        if a.rocm_host_compat:
            from rocm_host import GUARD_VARIANT
            require(report["verified_host"] and report["verified_host"]["variant"] == GUARD_VARIANT
                    and report["verified_host"]["wheel_sha256"] == a.host_wheel_sha256
                    and report["verified_host"].get("import_origin_verified") is True,
                    "missing verified guard-only host evidence")
        save_json(summary,report)
        root = verify_model(model)
        require(bool(a.prompt_file)==bool(a.prompt_sha256),"provide both prompt file and digest")
        targets={}
        source=None
        if a.prompt_file:
            import hashlib
            with a.prompt_file.open("rb") as stream:
                raw=stream.read(MAX_CONTROL_BYTES+1)
            require(len(raw)<=MAX_CONTROL_BYTES,"private prefix file exceeds bound")
            require(re.fullmatch(r"[0-9a-f]{64}",a.prompt_sha256)
                    and hashlib.sha256(raw).hexdigest()==a.prompt_sha256,"prompt digest mismatch")
            data = json.loads(raw)
            require(set(data) in ({"model_fingerprint","prompts"},
                                  {"model_fingerprint","prompts","targets","source"})
                    and data["model_fingerprint"]==report["model_fingerprint"],"prompt model mismatch")
            prompts=data["prompts"]
            targets=data.get("targets",{})
            source=data.get("source")
            if source is not None:
                require(isinstance(source,dict) and set(targets)==set(prompts),
                        "missing targeted prefix provenance")
                for name,target in targets.items():
                    require(type(target["token_id"]) is int and target["token_id"]>=0
                            and type(target["position"]) is int and target["position"]==len(prompts[name])
                            and all(type(target[k]) in (int,float) and math.isfinite(target[k])
                                    for k in ("reference_logprob","candidate_logprob","abs_delta_nats")),
                            "invalid targeted prefix metadata")
            report["prompt_sha256"] = a.prompt_sha256
        else:
            prompts = tokenize_corpus(root, {name: CORPUS[name] for name in NAMES},
                                      env, output/"tokenizer")
            verify_model(model)
        prompts = validate_prompts(prompts,cell["max_len"])
        save_json(output/"prompt_ids.json",prompts)
        baseline=idle_baseline(a.expected_gpus)
        wait_memory_release(baseline,output/"baseline.json")
        raw_config=bounded_json((root/"config.json").resolve(strict=True),MAX_CONTROL_BYTES)
        vocab=raw_config.get("text_config",raw_config).get("vocab_size")
        require(all(target["token_id"]<vocab for target in targets.values()),"target token outside vocabulary")
        envelope=memory_envelope(cell,prompts,vocab,baseline,
                    batched_tokens=a.capture_max_batched_tokens,requested_gmu=a.capture_gmu)
        report["memory_envelope"]=envelope
        # The calculated cap may differ slightly as idle telemetry varies.
        # Match the actual launch envelope, not that transient upper bound.
        effective={k:v for k,v in envelope.items() if k!="gmu_cap"}
        context={"commit":commit,"plan_sha256":a.plan_sha256,"cell":cell,
                 "model_fingerprint":report["model_fingerprint"],"prompts":prompts,
                 "policy":POLICY,"precision_controls":PRECISION_CONTROLS,"seed":SEED,"decode_steps":DECODE_STEPS,
                 "wheels":report["wheels"],"host_wheel_sha256":a.host_wheel_sha256,
                 "verified_host":report["verified_host"],"lds_dtype":a.lds_dtype,
                 "rocm_host_compat":a.rocm_host_compat,"gpu_masks":report["gpu_masks"],
                 "expected_gpus":a.expected_gpus,
                 "hsa_overrides":report["hsa_overrides"],
                 "host_fingerprint":host_fingerprint(hardware,baseline),"envelope":effective,
                 "probe_sha256":digest(ROOT/"scripts/capture_probe.py"),
                 "observe_schedule":bool(a.observe_schedule or a.gdn_layer),
                 "gdn_layers":sorted(a.gdn_layer),"targets":targets,"prefix_source":source}
        context_sha=fingerprint(context)
        report["capture_context_sha256"]=context_sha
        save_json(summary,report)
        captured = {}
        for arm in arms:
            verify_model(model)
            folder = output/arm
            folder.mkdir(mode=0o700)
            cfg = folder/"config.json"
            result = folder/"result.json"
            save_json(cfg,{"arm":arm,"cell":cell,"model":model,"prompts":prompts,
                           "envelope":effective,"context":context,"context_sha256":context_sha})
            step = report["arms"][arm]
            step.update(status="running",evidence=f"{arm}/result.json",route_request=arm_controls(cell,arm))
            save_json(summary,report)
            begin = time.monotonic()
            try:
                local = private_caches(dict(env,**arm_controls(cell,arm),ALU_C16_LOGITS_WORKER="1"),folder)
                if a.lds_dtype:
                    local.update(ALU_LDS_DTYPE=a.lds_dtype,ALU_CI_ISOLATED_RUNNER="1")
                wait_memory_release(baseline,folder/"before.json")
                status=run_qualified_worker([sys.executable,"-I",str(Path(__file__).resolve()),
                                    "--internal-worker",str(cfg),str(result)],
                                   env=local,directory=folder,log=folder/"worker.log",timeout=a.timeout)
                step["exit_code"]=status
                # run_qualified_worker returns only after its group is gone.
                # Independently check VRAM before accepting a capture/next arm.
                wait_memory_release(baseline,folder/"release.json")
                require(status==0,"offline full-logit worker failed")
                require_idle()
                verify_model(model)
                step.update(capture_route_evidence(folder/"worker.log",context,arm))
                value=bounded_json(result,MAX_CAPTURE_BYTES)
                requests=validate_capture(value,arm,prompts,report["model_fingerprint"],context=context)
                inventory=state_inventory(folder,value,context)
                step["actual_schedule"]=validate_probe_schedule(value,context,requests)
                step["state_coverage"]=inventory["coverage"]
                comparisons=self_compare(requests,prompts,arm)
                del requests,value,inventory
                checked_checkout(commit)
                receipt=folder/"capture.json"
                save_json(receipt,{"schema":2,"arm":arm,"context":context,"context_sha256":context_sha,
                    "files":{name:digest(folder/name) for name in ("result.json","release.json","worker.log","ipc.json")}})
                receipt_sha=digest(receipt)
                captured[arm]=(receipt,receipt_sha)
                step.update(status="captured",self_comparisons=comparisons,
                            receipt=f"{arm}/capture.json",receipt_sha256=receipt_sha)
            except BaseException as exc:
                step.update(status="failed",error=type(exc).__name__+": "+str(exc))
                raise
            finally:
                step["worker_log"]=log_evidence(folder/"worker.log",
                    sealed=step["status"]=="captured")
                step["elapsed_seconds"]=round(time.monotonic()-begin,3)
                save_json(summary,report)
        checked_checkout(commit)
        if a.capture_arm:
            # Capture is deliberately not a paired qualification claim.
            report["status"]="single-arm-captured; matched-not-tested"
            require(all(x["status"]=="passed" for x in report["arms"][a.capture_arm]["self_comparisons"].values()),
                    "single-arm self comparison failed; sealed evidence retained")
            return
        report["comparisons"]={}
        for arm,pair in captured.items():
            if arm in ("compat","invariant-compat"):
                continue
            reference="invariant-compat" if arm=="invariant-active" else "compat"
            report["comparisons"][arm]=compare_receipts(*captured[reference],*pair)
            if arm in QR_CANDIDATES:
                report["comparisons"][arm+"-vs-qr-reference"]=compare_receipts(*captured["qr-reference"],*pair)
        for step in report["arms"].values():
            step["status"]="passed" if all(x["status"]=="passed" for x in step["self_comparisons"].values()) else "failed"
        checked_checkout(commit)
        require(all(x["status"]=="bounded-eager-full-logit-pair-passed" for x in report["comparisons"].values())
                and all(x["status"]=="passed" for x in report["arms"].values()),
                "full-logit or batch-order numerical gate failed")
        report["status"]="bounded-eager-full-logit-gates-passed"
    except BaseException as exc:
        report.update(status="failed",error=type(exc).__name__+": "+str(exc))
        for step in report["arms"].values():
            if step["status"]=="not-tested":
                step["reason"]="prior failure or aborted run"
        raise
    finally:
        save_json(summary,report)


if __name__=="__main__":
    if len(sys.argv)==4 and sys.argv[1]=="--internal-worker":
        worker(Path(sys.argv[2]),Path(sys.argv[3]))
    elif len(sys.argv)>1 and sys.argv[1]=="--compare-captures":
        sys.exit(compare_only(sys.argv[2:]))
    else:
        controller()
