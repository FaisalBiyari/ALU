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
                                read_plan, verify_model, tokenize_corpus)
from model_numerics import POLICY, full_logit_metrics

MAX_VOCAB = 300000
DECODE_STEPS = 2
NAMES = ("short", "math", "code")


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
                  tensor_parallel_size=cell["tp"], gpu_memory_utilization=cell["gmu"],
                  max_model_len=cell["max_len"], max_num_seqs=3,
                  max_num_batched_tokens=cell["mbt"], enforce_eager=True,
                  enable_prefix_caching=False, seed=SEED,
                  disable_custom_all_reduce=(bool(lds_dtype) or dtype == "bfloat16" or arm in ("compat", "custom-ar-disabled",
                                                      "invariant-compat", "invariant-active")),
                  logprobs_mode="raw_logits", max_logprobs=-1)
    if lds_dtype:
        kwargs["attention_backend"] = "TRITON_ATTN"
    if model["int4"]:
        kwargs["quantization"] = "gptq"
    if model["language_model_only"]:
        kwargs.update(language_model_only=True, skip_mm_profiling=True)
    # Pre-check vocabulary from the local config before allocating unbounded
    # full-vocabulary output. Verify the loaded model's effective config too.
    raw = json.loads((Path(model["path"]) / "config.json").read_text())
    vocab = raw.get("text_config", raw).get("vocab_size")
    require(type(vocab) is int and 1 < vocab <= MAX_VOCAB, "model vocabulary exceeds diagnostic bound")
    require(all(i < vocab for ids in prompts.values() for i in ids), "prompt token outside vocabulary")
    report = {"status": "running", "arm": arm, "vocab": vocab, "config": kwargs,
              "model_fingerprint": model_fingerprint(model), "requests": {}}
    save_json(result_path, report)
    try:
        llm = LLM(**kwargs)
        actual = llm.model_config
        require(str(actual.dtype) == "torch." + dtype, "host changed requested model dtype")
        report["resolved_model_dtype"] = str(actual.dtype)
        require(actual.logprobs_mode == "raw_logits" and actual.max_logprobs == -1
                and actual.get_vocab_size() == vocab and actual.enforce_eager is True,
                "host did not honor full raw-logit eager contract")
        params = SamplingParams(temperature=0, seed=SEED, max_tokens=DECODE_STEPS,
                                ignore_eos=True, detokenize=False, logprobs=-1)
        def run(names, prefix):
            results = llm.generate([TokensPrompt(prompt_token_ids=prompts[n]) for n in names],
                                   params, use_tqdm=False)
            require(len(results) == len(names), "offline request count mismatch")
            for name, output in zip(names,results,strict=True):
                report["requests"][prefix+name] = extract_output(output,prompts[name],vocab)
            save_json(result_path,report)
        names = sorted(prompts)
        for name in names:
            run([name], "singleton/")
        run(names, "batch/")
        run(list(reversed(names)), "reverse/")
        run([names[0]], "repeat/")
        # Exit the process normally; the controller requires all descendants
        # and GPU clients to disappear before another arm may start.
        report["status"] = "captured"
    except BaseException as exc:
        report.update(status="failed", error=type(exc).__name__ + ": " + str(exc))
        raise
    finally:
        save_json(result_path,report)


def validate_capture(value, arm, prompts, fingerprint):
    require(value["status"] == "captured" and value["arm"] == arm
            and value["model_fingerprint"] == fingerprint
            and value["config"]["logprobs_mode"] == "raw_logits"
            and value["config"]["max_logprobs"] == -1 and value["config"]["enforce_eager"] is True,
            "missing or mismatched offline evidence")
    vocab = value["vocab"]
    require(type(vocab) is int and 1 < vocab <= MAX_VOCAB, "invalid evidence vocabulary")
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
    return requests


def controller():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--commit",required=True)
    p.add_argument("--plan",type=Path,required=True)
    p.add_argument("--plan-sha256",required=True)
    p.add_argument("--cell",required=True,help="one eager qualification-profile cell")
    p.add_argument("--arm",action="append",default=[],help="extra control from serving plan (repeatable)")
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
    require(bool(a.host_wheel)==bool(a.host_wheel_sha256),"provide host wheel and SHA-256 together")
    if a.host_wheel:
        require(re.fullmatch(r"[0-9a-f]{64}",a.host_wheel_sha256),"trusted host SHA-256 required")
    if a.rocm_host_compat:
        require(a.host_wheel and not a.lds_dtype, "guard-only host requires its approved wheel")
    if a.lds_dtype:
        from lds_host import validate_lds_cells
        require(a.host_wheel, "LDS compatibility requires verified host wheel")
        validate_lds_cells(a.lds_dtype, [cell], plan["models"])
    arms = ["compat","active",*a.arm]
    require(len(arms)==len(set(arms)) and set(arms)<=set(cell["arms"])
            and ("invariant-active" in arms)==("invariant-compat" in arms),
            "extra arms must be unique, approved in cell, and invariant arms paired")
    model = plan["models"][cell["model"]]
    output = a.output_dir.expanduser().resolve()
    require(not output.is_relative_to(ROOT),"outputs must be outside checkout")
    output.mkdir(mode=0o700,parents=True,exist_ok=False)
    env = worker_environment(prepared_env,allow_override=a.allow_hsa_override)
    report = {"schema":1,"commit":commit,"plan_sha256":a.plan_sha256,
              "cell":cell,"model_fingerprint":model_fingerprint(model),"policy":POLICY,
              "lds_dtype":a.lds_dtype,"rocm_host_compat":a.rocm_host_compat,
              "host_wheel_sha256":a.host_wheel_sha256,
              "wheels":{"engine":a.engine_sha256,"addon":a.addon_sha256},
              "gpu_masks":{k:env[k] for k in sorted(MASKS) if k in env},
              "hsa_overrides":{k:v for k,v in env.items() if k.startswith("HSA_OVERRIDE_GFX_VERSION")},
              "arms":{name:{"status":"not-tested"} for name in arms},"status":"running",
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
        if a.prompt_file:
            import hashlib
            raw = a.prompt_file.read_bytes()
            require(re.fullmatch(r"[0-9a-f]{64}",a.prompt_sha256)
                    and hashlib.sha256(raw).hexdigest()==a.prompt_sha256,"prompt digest mismatch")
            data = json.loads(raw)
            require(set(data)=={"model_fingerprint","prompts"}
                    and data["model_fingerprint"]==report["model_fingerprint"],"prompt model mismatch")
            prompts = data["prompts"]
            report["prompt_sha256"] = a.prompt_sha256
        else:
            prompts = tokenize_corpus(root, {name: CORPUS[name] for name in NAMES},
                                      env, output/"tokenizer")
            verify_model(model)
        prompts = validate_prompts(prompts,cell["max_len"])
        save_json(output/"prompt_ids.json",prompts)
        captured = {}
        for arm in arms:
            verify_model(model)
            folder = output/arm
            folder.mkdir(mode=0o700)
            cfg = folder/"config.json"
            result = folder/"result.json"
            save_json(cfg,{"arm":arm,"cell":cell,"model":model,"prompts":prompts})
            step = report["arms"][arm]
            step.update(status="running",evidence=f"{arm}/result.json",route_request=ARMS[arm])
            save_json(summary,report)
            begin = time.monotonic()
            try:
                local = private_caches(dict(env,**ARMS[arm],ALU_C16_LOGITS_WORKER="1"),folder)
                if a.lds_dtype:
                    local.update(ALU_LDS_DTYPE=a.lds_dtype,ALU_CI_ISOLATED_RUNNER="1")
                require(run_qualified_worker([sys.executable,"-I",str(Path(__file__).resolve()),
                                    "--internal-worker",str(cfg),str(result)],
                                   env=local,directory=folder,log=folder/"worker.log",timeout=a.timeout)==0,
                        "offline full-logit worker failed")
                require_idle()
                verify_model(model)
                if a.lds_dtype:
                    from lds_host import route_evidence
                    step["lds_launch_policy_evidence"] = route_evidence(
                        folder / "worker.log", a.lds_dtype, tp=cell["tp"],
                        heads=cell.get("lds_head_sizes"),
                        invariant=arm in ("invariant-compat","invariant-active"))
                    if arm in ("invariant-compat","invariant-active"):
                        from rocm_host import invariant_gemm_evidence
                        step["invariant_gemm_evidence"] = invariant_gemm_evidence(folder/"worker.log",cell["tp"])
                requests = validate_capture(json.loads(result.read_text()),arm,prompts,report["model_fingerprint"])
                captured[arm]=requests
                strict = arm in ("invariant-active","invariant-compat")
                comparisons = {}
                for name in sorted(prompts):
                    for prefix in ("batch/","reverse/","repeat/"):
                        other=prefix+name
                        if other in requests:
                            comparisons[other]=compare_output(requests["singleton/"+name],
                                                               requests[other],strict=strict)
                step.update(status="captured",self_comparisons=comparisons)
            except BaseException as exc:
                step.update(status="failed",error=type(exc).__name__+": "+str(exc))
                raise
            finally:
                step["worker_log"]=log_evidence(folder/"worker.log",
                    sealed=step["status"]=="captured")
                step["elapsed_seconds"]=round(time.monotonic()-begin,3)
                save_json(summary,report)
        report["comparisons"]={arm:compare_inventory(captured["compat"],value)
            for arm,value in captured.items() if arm not in ("compat","invariant-compat","invariant-active")}
        if "invariant-active" in captured:
            report["comparisons"]["invariant-active"]=compare_inventory(
                captured["invariant-compat"],captured["invariant-active"],strict=True)
        for step in report["arms"].values():
            step["status"]="passed" if all(x["status"]=="passed" for x in step["self_comparisons"].values()) else "failed"
        checked_checkout(commit)
        require(all(x["status"]=="passed" for x in report["comparisons"].values())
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
    else:
        controller()
