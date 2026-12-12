#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""C16.3: isolated, authenticated, local vLLM serving comparisons.

This is a deterministic API regression matrix, not a benchmark or certification
of native routes, full logits, BF16 acceleration, or production maximum context.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alu_deploy import ROOT, check_target, digest, require, require_isolated_runner, serve_command, parser as deploy_parser
from run_rocm_ci import checked_checkout, qualification_env
from run_gpu_qualification import worker_environment, MASKS
from qualification_runtime import (private_caches, require_idle, run_qualified_worker,
                                   save_json, stop_group, short_ipc, port_available, log_evidence)
from model_numerics import POLICY, delta_metrics, logprob_gate, ranked_tail
from qualification_evidence import MAX_CONTROL_BYTES, read_evidence_json
from qualification_policy import (QR_ROUTES, QR_CANDIDATES, qr_controls, validate_qr_cell,
                                  qr_route_evidence, PRECISION_CONTROLS)

SEED = 160034
# Text is tokenized once with the local model's tokenizer, then identical token
# IDs are sent in all arms. No production prompts or arbitrary endpoint URLs.
CORPUS = {
    "short": "Complete this sentence: Water freezes at",
    "math": "Give the result of 17 + 25, followed by a short explanation.",
    "code": "Write a Python function that returns the larger of two integers.",
    "medium": "Explain the difference between a cache and persistent storage. " * 40,
    "prefix-a": "A shared prefix about computer architecture. " * 80 + "Explain latency.",
    "prefix-b": "A shared prefix about computer architecture. " * 80 + "Explain throughput.",
    "long": "A deterministic test of a repeated input sequence. " * 720,
}
ARMS = {
    "compat": {"ALU_PLATFORM_COMPAT_ONLY": "1"},
    "active": {},
    "master-disabled": {"ALU_DISABLE": "1", "ALU_FORCE": "1"},
    "custom-ar-disabled": {"ALU_DISABLE_CUSTOM_AR": "1", "ALU_FORCE_CUSTOM_AR": "1"},
    "backend-disabled": {"ALU_DISABLE_BACKEND": "1"},
    "triton-pin-disabled": {"ALU_DISABLE_TRITON_PIN": "1"},
    "w4a16-disabled": {"ALU_W4A16_DISABLE": "1", "ALU_FORCE_W4A16": "1"},
    "norm-disabled": {"ALU_DISABLE_NORM": "1", "ALU_FORCE_GEMM": "1"},
    "gemm-disabled": {"ALU_DISABLE_GEMM": "1"},
    "logits-disabled": {"ALU_DISABLE_LOGITS": "1"},
    "gdn-decode-disabled": {"ALU_DISABLE_GDN_DECODE": "1"},
    "gdn-prefill-disabled": {"ALU_DISABLE_GDN_PREFILL": "1"},
    "qr-disabled": {"ALU_DISABLE_QUICK_REDUCE": "1"},
    "act-disabled": {"ALU_DISABLE_ACT": "1"},
    "invariant-compat": {"ALU_PLATFORM_COMPAT_ONLY": "1", "VLLM_BATCH_INVARIANT": "1"},
    "invariant-active": {"VLLM_BATCH_INVARIANT": "1", "ALU_FORCE": "1"},
    "gdn-disabled": {"ALU_DISABLE_GDN_DECODE": "1", "ALU_DISABLE_GDN_PREFILL": "1"},
    **{name: {} for name in QR_ROUTES},
}


def arm_controls(cell, arm):
    return dict(ARMS[arm], **qr_controls(cell, arm))
# Comparisons are against a matched compatibility arm; master-disable is a
# separate requested stock route, not automatically proof that host is stock.
# Numerical limits are frozen by model_numerics.POLICY before execution.
MAX_RESPONSE = 32 * 1024 * 1024


def read_plan(path, expected_gpus, expected_sha256=None):
    data = read_evidence_json(path, MAX_CONTROL_BYTES, sha256=expected_sha256, label="sealed plan")
    require(isinstance(data, dict) and set(data) == {"schema", "models", "cells"}
            and type(data["schema"]) is int and data["schema"] == 1, "invalid matrix plan")
    require(isinstance(data["models"], dict) and data["models"], "missing models")
    for name, model in data["models"].items():
        require(re.fullmatch(r"[a-zA-Z0-9_-]+", name) and isinstance(model, dict)
                and set(model) == {"path", "files", "int4", "language_model_only"}
                and type(model["int4"]) is bool and type(model["language_model_only"]) is bool,
                "invalid local model specification")
        require(isinstance(model["path"], str) and Path(model["path"]).is_absolute(),
                "absolute local model directory required")
        require(isinstance(model["files"], dict) and "config.json" in model["files"]
                and any(n.endswith(".safetensors") for n in model["files"]),
                "complete model file digest inventory required")
        for n, sha in model["files"].items():
            require(isinstance(n, str) and n and not Path(n).is_absolute()
                    and ".." not in Path(n).parts and Path(n).as_posix() == n
                    and isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{64}", sha),
                    "invalid model digest entry")
    require(isinstance(data["cells"], list) and data["cells"], "empty matrix")
    names = set()
    for cell in data["cells"]:
        required = {"id", "model", "tp", "graphs", "profile", "max_len",
                    "gmu", "max_seqs", "mbt", "arms"}
        require(isinstance(cell, dict) and required <= set(cell) <= required | {"dtype", "lds_head_sizes"},
                "invalid matrix cell")
        dtype = cell.get("dtype", "float16")
        require(dtype in ("float16", "bfloat16"), "invalid explicit model dtype")
        name = cell["id"]
        require(isinstance(name, str) and re.fullmatch(r"[a-zA-Z0-9_-]+", name)
                and name not in names, "duplicate or invalid cell id")
        names.add(name)
        require(cell["model"] in data["models"] and type(cell["tp"]) is int
                and cell["tp"] in (1, 2, 4, 8), "invalid model or TP")
        require(type(cell["graphs"]) is bool and cell["profile"] in ("qualification", "tuned"),
                "explicit graph and profile required")
        if "lds_head_sizes" in cell:
            from lds_host import validate_lds_head_sizes
            validate_lds_head_sizes(cell["lds_head_sizes"])
            require(cell["profile"] == "qualification" and not data["models"][cell["model"]]["int4"],
                    "LDS head-size evidence requires unquantized qualification profile")
        if dtype == "bfloat16":
            require(cell["profile"] == "qualification" and not data["models"][cell["model"]]["int4"],
                    "BF16 cell requires unquantized qualification profile")
            require(cell["arms"] == ["compat", "active"],
                    "BF16 host diagnostic requires exactly the matched compat/active pair")
        require(all(type(cell[k]) is int and cell[k] > 0
                    for k in ("max_len", "max_seqs", "mbt"))
                and 512 <= cell["max_len"] <= 262144 and 3 <= cell["max_seqs"] <= 32,
                "invalid bounded serving dimensions (three concurrent requests required)")
        require(type(cell["gmu"]) in (int, float) and 0 < cell["gmu"] <= .95,
                "invalid GPU utilization")
        arms = cell["arms"]
        require(isinstance(arms, list) and len(arms) >= 2 and arms[:2] == ["compat", "active"]
                and all(a in ARMS for a in arms) and len(set(arms)) == len(arms),
                "require ordered matched compat/active arms, then distinct controls")
        require(("invariant-compat" in arms) == ("invariant-active" in arms),
                "batch-invariant comparison requires both arms")
        validate_qr_cell(cell)
    return data


def verify_model(model):
    root = Path(model["path"]).resolve(strict=True)
    require(root.is_dir(), "local model directory missing")
    # HF snapshot symlinks are allowed only to regular files. Hash all files
    # that the trusted local model directory exposes; no untracked config/code.
    files = {}
    for p in root.rglob("*"):
        require(not (p.is_symlink() and p.is_dir()), "model directory symlink unsupported")
        if p.is_file():
            files[p.relative_to(root).as_posix()] = p
        elif not p.is_dir():
            raise ValueError("unsupported model entry")
    require(set(files) == set(model["files"]), "model snapshot inventory drift")
    for name, p in sorted(files.items()):
        require(digest(p) == model["files"][name], "model hash mismatch: " + name)
    return root


def model_fingerprint(model):
    # Canonical hash of the exact approved file digest inventory.
    return hashlib.sha256(json.dumps(model["files"], sort_keys=True,
                                    separators=(",", ":")).encode()).hexdigest()


def request(port, path, *, key=None, payload=None, timeout=30):
    headers = {"Content-Type": "application/json"}
    if key is not None:
        headers["Authorization"] = "Bearer " + key
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                                 data=None if payload is None else json.dumps(
                                     payload, allow_nan=False).encode(), headers=headers)
    # Disable inherited proxy configuration. Redirects must never carry the key
    # outside the exact loopback listener.
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    try:
        with opener.open(req, timeout=timeout) as res:
            raw = res.read(MAX_RESPONSE + 1)
            require(len(raw) <= MAX_RESPONSE, "response exceeds bounded size")
            return res.status, json.loads(raw) if raw else None
    except urllib.error.HTTPError as exc:
        with exc:
            raw = exc.read(MAX_RESPONSE + 1)
        require(len(raw) <= MAX_RESPONSE, "error response exceeds bounded size")
        try:
            body = json.loads(raw)
        except (ValueError, UnicodeError):
            body = {"non_json_error": True}
        return exc.code, body


class StartupExit(RuntimeError):
    """Server actually exited before readiness; not a timeout or request error."""

    def __init__(self, code):
        super().__init__("server exited before readiness (status " + str(code) + ")")
        self.code = code


def wait_ready(proc, port, key, deadline):
    while time.monotonic() < deadline:
        code = proc.poll()
        if code is not None:
            raise StartupExit(code)
        try:
            health, _ = request(port, "/health", timeout=2)
            if health == 200:
                status, models = request(port, "/v1/models", key=key, timeout=2)
                if status == 200 and any(m.get("id") == "alu-c16" for m in models.get("data", [])):
                    require(proc.poll() is None, "server exited during readiness")
                    return
        except (OSError, urllib.error.URLError, TimeoutError):
            pass
        time.sleep(.5)
    raise TimeoutError("server readiness deadline exceeded")


def finite_probability(value):
    require(type(value) in (int, float) and math.isfinite(value) and value <= 0,
            "invalid or nonfinite log probability")
    return float(value)


def exact_ids(values):
    require(isinstance(values, list) and bool(values)
            and all(type(i) is int and i >= 0 for i in values), "missing exact token IDs")
    return values


def parse_completion(body, prompt):
    require(isinstance(body, dict) and isinstance(body.get("choices"), list)
            and len(body["choices"]) == 1, "invalid completion response")
    choice = body["choices"][0]
    require(exact_ids(choice.get("prompt_token_ids")) == prompt,
            "server prompt token IDs differ from approved prompt")
    ids = exact_ids(choice.get("token_ids"))
    require(choice.get("finish_reason") in ("stop", "length") and len(ids) <= 32,
            "incomplete or unexpected completion")
    lp = choice.get("logprobs")
    require(isinstance(lp, dict) and isinstance(lp.get("token_logprobs"), list)
            and len(lp["token_logprobs"]) == len(ids), "missing generated token probabilities")
    generated = [finite_probability(x) for x in lp["token_logprobs"]]
    # vLLM's prompt_logprobs list has no first-position prediction. Each
    # subsequent map must contain the actual prompt token, not just top-k.
    records = choice.get("prompt_logprobs", body.get("prompt_logprobs"))
    require(isinstance(records, list) and len(records) == len(prompt) and records[0] is None,
            "missing teacher-forced prompt probabilities")
    chosen = []
    for token, record in zip(prompt[1:], records[1:], strict=True):
        require(isinstance(record, dict) and str(token) in record, "missing chosen prompt token")
        entry = record[str(token)]
        value = entry.get("logprob") if isinstance(entry, dict) else entry
        chosen.append(finite_probability(value))
    usage = body.get("usage", {})
    require(usage.get("prompt_tokens") == len(prompt)
            and usage.get("completion_tokens") == len(ids), "token accounting mismatch")
    return {"prompt_token_ids": prompt, "token_ids": ids, "generated_logprobs": generated,
            "prompt_logprobs": chosen, "finish_reason": choice["finish_reason"]}


def payload(prompt):
    return {"model": "alu-c16", "prompt": prompt, "max_tokens": 32, "temperature": 0,
            "seed": SEED, "n": 1, "logprobs": 5, "prompt_logprobs": 0,
            "return_token_ids": True, "add_special_tokens": False}


def compare_pair(reference, active, *, strict=False):
    require(set(reference) == set(active) and bool(reference), "incomplete matched request inventory")
    ref_prompt, act_prompt, ref_generated, act_generated = [], [], [], []
    divergences, tails, per_request = [], [], {}
    for name in sorted(reference):
        x, y = reference[name], active[name]
        require(x["prompt_token_ids"] == y["prompt_token_ids"], "misaligned prompt token IDs")
        a, b = x["prompt_logprobs"], y["prompt_logprobs"]
        ref_prompt.extend(a); act_prompt.extend(b)
        tails.extend(ranked_tail(a, b, x["prompt_token_ids"], name))
        per_request[name] = {"prompt": delta_metrics(a,b)}
        if x["token_ids"] != y["token_ids"] or x["finish_reason"] != y["finish_reason"]:
            divergences.append(name)
        else:
            a, b = x["generated_logprobs"], y["generated_logprobs"]
            ref_generated.extend(a); act_generated.extend(b)
            per_request[name]["generated"] = delta_metrics(a,b)
    prompt = delta_metrics(ref_prompt, act_prompt)
    generated = (delta_metrics(ref_generated, act_generated) if ref_generated else
                 {"count": 0, "mean_abs": None, "max_abs": None, "p99_abs": None,
                  "above_0_1": 0, "above_0_5": 0, "fraction_above_0_1": None})
    gate = logprob_gate(prompt, generated, divergences, strict=strict)
    # A pooled average can hide a short request's regression. Apply the same
    # limits per request, without changing the historical global tail counts.
    for name, row in per_request.items():
        local = logprob_gate(row["prompt"], row.get("generated", {"count": 0}),
                             [name] if name in divergences else [], strict=strict)
        row["gate"] = local
        if local["status"] == "failed":
            gate["reasons"].append(name + ": " + "; ".join(local["reasons"]))
    gate["status"] = "failed" if gate["reasons"] else "passed"
    return {"matched_requests": len(reference), "token_divergences": divergences,
            "prompt_logprob_delta_nats": prompt,
            "generated_logprob_delta_nats_identical_histories": generated,
            "worst_prompt_positions": sorted(tails, key=lambda x: (-x["abs_delta_nats"],
                                      x["request"], x["position"]))[:20],
            "per_request": per_request, "gate": gate,
            "numerical_equivalence": "bounded-logprob-gate-" + gate["status"],
            "full_logit_equivalence": "not-tested"}



# Tokenization may import PyTorch indirectly. Do not import it in the
# controller, whose dynamic loader environment was fixed at Python startup.
# The child sees the same sanitized SDK environment as the other workers.
TOKENIZER = """import json, sys
from pathlib import Path
from transformers import AutoTokenizer
cfg = json.loads(Path(sys.argv[1]).read_text())
tok = AutoTokenizer.from_pretrained(cfg["model"], local_files_only=True,
                                    trust_remote_code=False)
data = {name: tok.encode(value, add_special_tokens=False)
        for name, value in cfg["corpus"].items()}
Path(sys.argv[2]).write_text(json.dumps(data, allow_nan=False))
"""


def tokenize_corpus(root, corpus, env, directory):
    directory.mkdir(mode=0o700)
    config = directory / "input.json"
    output = directory / "tokens.json"
    save_json(config, {"model": str(root), "corpus": corpus})
    local = private_caches(env, directory)
    local.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    require(run_qualified_worker(
        [sys.executable, "-I", "-c", TOKENIZER, str(config), str(output)],
        env=local, directory=directory, log=directory / "tokenizer.log",
        timeout=600) == 0, "local tokenizer worker failed")
    data = json.loads(output.read_text())
    require(isinstance(data, dict) and set(data) == set(corpus),
            "tokenizer request inventory mismatch")
    return {name: exact_ids(ids) for name, ids in data.items()}


def launcher_args(cell, model, directory, port):
    args = ["serve", "--model", model["path"], "--served-name", "alu-c16",
            "--host", "127.0.0.1", "--port", str(port),
            "--tp", str(cell["tp"]), "--profile", cell["profile"],
            "--graphs" if cell["graphs"] else "--no-graphs",
            "--max-len", str(cell["max_len"]), "--max-seqs", str(cell["max_seqs"]),
            "--mbt", str(cell["mbt"]), "--gmu", str(cell["gmu"]),
            "--api-key-file", str(directory / "api-key"), "--cache-root", str(directory / "serve-cache")]
    if cell.get("dtype", "float16") == "bfloat16":
        args.extend(["--dtype", "bfloat16"])
    if model["int4"]:
        args.append("--int4")
    if model["language_model_only"]:
        args += ["--language-model-only", "--skip-mm-profiling"]
    return args


def run_arm(cell, model, arm, prompts, env, directory, port, startup_timeout, request_timeout,
            *, lds_dtype=None, rocm_host_compat=False):
    directory.mkdir(mode=0o700)
    result_file = directory / "result.json"
    report = {"status": "running", "route_request": arm_controls(cell, arm),
              "lds_dtype": lds_dtype, "rocm_host_compat": rocm_host_compat,
              "requested_model_dtype": cell.get("dtype", "float16"),
              "requested_cache_dtype": "auto" if cell.get("dtype") == "bfloat16" else "float16",
              "startup": "not-ready",
              "requests": {}, "authentication": {}, "route_evidence": "manual-review-required",
              "graph_replay": "manual-review-required" if cell["graphs"] else "not-requested"}
    save_json(result_file, report)
    started = time.monotonic()
    try:
        local = private_caches(dict(env, **arm_controls(cell, arm)), directory)
        outcome = {}
        with short_ipc(local, directory, outcome=outcome) as local:
            result = _run_arm(cell, model, arm, prompts, local, directory, port,
                              startup_timeout, request_timeout, lds_dtype, report, started,
                              rocm_host_compat=rocm_host_compat)
            if result["status"] != "api-regression-passed":
                outcome["qualification_failed"] = True
            return result
    except BaseException as exc:
        report["status"] = "failed"
        report.setdefault("error", type(exc).__name__ + ": " + str(exc))
        raise
    finally:
        report["elapsed_seconds"] = round(time.monotonic() - started, 3)
        save_json(result_file, report)


def _run_arm(cell, model, arm, prompts, local, directory, port,
             startup_timeout, request_timeout, lds_dtype, report, started, *, rocm_host_compat=False):
    result_file = directory / "result.json"
    proc = None
    key = secrets.token_urlsafe(48)
    key_file = directory / "api-key"
    pool = None
    key_created = False
    # Preserve the tuned launcher's original OMP defaults.
    if cell["profile"] == "tuned":
        local.pop("OMP_NUM_THREADS", None)
    # SIGALRM is a whole-arm deadline in addition to per-operation timeouts.
    # Requests run on worker threads only for the three-way concurrency test;
    # their sockets have bounded timeouts and the server is killed on failure.
    def deadline_expired(signum, frame):
        raise TimeoutError("whole serving arm deadline exceeded")
    previous_handler = signal.signal(signal.SIGALRM, deadline_expired)
    signal.alarm(startup_timeout + (len(prompts) + 9) * request_timeout + 210)
    try:
        # Create the secret only inside the cleanup boundary, owner-only from
        # the first write. Never place it in argv, JSON or an environment dump.
        fd = os.open(key_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        key_created = True
        with os.fdopen(fd, "w", encoding="ascii") as stream:
            stream.write(key + "\n")
        args = launcher_args(cell, model, directory, port)
        if lds_dtype:
            from lds_host import lds_flag
            args.append(lds_flag(lds_dtype))
        if rocm_host_compat:
            args.append("--rocm-host-compat")
        argv = [sys.executable, "-I", str(ROOT / "scripts/alu_deploy.py"), *args]
        report["argv"] = argv
        report["ipc_path"] = local["VLLM_RPC_BASE_PATH"]
        parsed = deploy_parser().parse_args(args)
        preview_env = dict(local)
        report["managed_argv"] = serve_command(parsed, preview_env)
        # Direct CPU unit fixtures may call run_arm without the controller.
        # Real qualification workers must carry the frozen policy.
        if local.get("ALU_C16_WORKER") == "1":
            require(all(preview_env.get(k) == v for k,v in
                        dict(PRECISION_CONTROLS, **arm_controls(cell,arm)).items()),
                    "managed launch altered sealed route or precision controls")
        report["effective_controls"] = {k: v for k, v in preview_env.items()
                                        if k.startswith("ALU_") or k in MASKS
                                        or k.startswith("HSA_OVERRIDE_GFX_VERSION")
                                        or k in ("VLLM_BATCH_INVARIANT", "VLLM_TRITON_FORCE_FIRST_CONFIG")}
        save_json(result_file, report)
        require_idle()
        port_available(port, timeout=150)
        with (directory / "server.log").open("x", encoding="utf-8") as log:
            proc = subprocess.Popen(argv, cwd="/", env=local, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            wait_ready(proc, port, key, time.monotonic() + startup_timeout)
            report["startup"] = "passed"
            report["authentication"]["health-without-key"] = request(port, "/health", timeout=request_timeout)[0]
            require(report["authentication"]["health-without-key"] == 200,
                    "unexpected unauthenticated health response")
            report["startup_seconds"] = round(time.monotonic() - started, 3)
            # Authenticate every arm; never serialize the API key itself.
            for label, supplied in (("missing", None), ("wrong", "not-the-key"), ("correct", key)):
                status, _ = request(port, "/v1/models", key=supplied, timeout=request_timeout)
                report["authentication"][label] = status
                require(status == 200 if label == "correct" else status in (401, 403),
                        "protected model route authentication failed")
            short = payload(prompts["short"])
            for label, supplied in (("inference-missing", None), ("inference-wrong", "not-the-key")):
                status, _ = request(port, "/v1/completions", key=supplied, payload=short,
                                    timeout=request_timeout)
                report["authentication"][label] = status
                require(status in (401, 403), "protected inference authentication failed")
            def run_one(prompt):
                begin = time.monotonic()
                status, body = request(port, "/v1/completions", key=key, payload=payload(prompt),
                                       timeout=request_timeout)
                if status != 200:
                    # Retain the bounded error reason (e.g. sampler NaN) in
                    # the private report, without serializing credentials.
                    message = body.get("error", body) if isinstance(body, dict) else body
                    if isinstance(message, dict):
                        message = message.get("message", message.get("type", "unspecified error"))
                    detail = str(message).replace(key, "[REDACTED]")[:2048]
                    raise ValueError(f"completion returned HTTP {status}: {detail}")
                result = parse_completion(body, prompt)
                result["elapsed_seconds"] = round(time.monotonic() - begin, 3)
                return result
            for name, prompt in prompts.items():
                report["requests"][name] = run_one(prompt)
                save_json(result_file, report)
            report["requests"]["warm-repeat"] = run_one(prompts["short"])
            pool = ThreadPoolExecutor(max_workers=3)
            try:
                futures = {name: pool.submit(run_one, prompts[name])
                           for name in ("short", "math", "code")}
                for name, future in futures.items():
                    report["requests"]["concurrent-" + name] = future.result(timeout=request_timeout + 5)
                    save_json(result_file, report)
            finally:
                # Cancel work not yet started. Join outstanding requests only
                # after stopping this server, so none can reach the next arm.
                pool.shutdown(wait=False, cancel_futures=True)
            repeat_pairs = (("short", "warm-repeat"), ("short", "concurrent-short"),
                            ("math", "concurrent-math"), ("code", "concurrent-code"))
            strict = arm in ("invariant-active", "invariant-compat")
            report["self_comparisons"] = {
                repeat: compare_pair({name: report["requests"][name]},
                                     {name: report["requests"][repeat]}, strict=strict)
                for name, repeat in repeat_pairs}
            report["self_token_divergences"] = [name for name, value in
                report["self_comparisons"].items() if value["token_divergences"]]
            require(proc.poll() is None, "server died during requests")
            if lds_dtype:
                from lds_host import route_evidence
                report["lds_launch_policy_evidence"] = route_evidence(
                    directory / "server.log", lds_dtype, tp=cell["tp"],
                    heads=cell.get("lds_head_sizes"), invariant=strict)
                if strict:
                    from rocm_host import invariant_gemm_evidence
                    report["invariant_gemm_evidence"] = invariant_gemm_evidence(directory / "server.log", cell["tp"])
            report["status"] = ("failed" if any(value["gate"]["status"] != "passed"
                for value in report["self_comparisons"].values()) else "api-regression-passed")
    except BaseException as exc:
        report["status"] = "failed"
        report["error"] = (type(exc).__name__ + ": " + str(exc)).replace(key, "[REDACTED]")
        if isinstance(exc, StartupExit):
            report["startup_exit_code"] = exc.code
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous_handler)
        try:
            if proc is not None:
                stop_group(proc)
                if pool is not None:
                    pool.shutdown(wait=True, cancel_futures=True)
                require_idle()
                report["process_group_and_idle"] = "passed"
                port_available(port, timeout=150)
                report["teardown"] = "passed"
            else:
                report["teardown"] = "not-started"
        except BaseException as exc:
            report["status"] = "failed"
            report["teardown"] = "failed; reset isolated worker"
            report["teardown_error"] = (type(exc).__name__ + ": " + str(exc)).replace(key, "[REDACTED]")
            raise
        finally:
            if key_created:
                key_file.unlink(missing_ok=True)
            report["server_log"] = log_evidence(directory / "server.log",
                sealed=report.get("process_group_and_idle") == "passed")
            report["elapsed_seconds"] = round(time.monotonic() - started, 3)
            save_json(result_file, report)
    if arm in QR_ROUTES:
        try:
            report["qr_route_evidence"] = qr_route_evidence(directory / "server.log", cell, arm)
        except Exception as exc:
            report.update(status="failed", error=str(exc))
            save_json(result_file, report)
            raise
        save_json(result_file, report)
    return report


def select_single_arm(plan, cells, single_arm=None, bf16_arm=None):
    """Select one independently reset diagnostic, never a matched pass."""
    require(not (single_arm and bf16_arm), "choose only one single-arm option")
    arm = single_arm or bf16_arm
    if arm is None:
        return None
    require(arm in ("compat", "active") and len(cells) == 1,
            "single-arm diagnostic requires exactly one explicit cell")
    matches = [c for c in plan["cells"] if c["id"] == cells[0]]
    require(len(matches) == 1, "unknown diagnostic cell")
    cell = matches[0]
    require(cell["profile"] == "qualification" and not plan["models"][cell["model"]]["int4"]
            and cell["arms"] == ["compat", "active"],
            "single-arm diagnostic requires an unquantized qualification pair")
    if bf16_arm:
        require(cell.get("dtype") == "bfloat16", "--bf16-arm requires a BF16 cell")
    return arm


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--commit", required=True)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--plan-sha256", required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--engine-sha256", required=True)
    p.add_argument("--addon", type=Path, required=True)
    p.add_argument("--addon-sha256", required=True)
    p.add_argument("--expected-gpus", type=int, required=True)
    p.add_argument("--allow-hsa-override", action="store_true")
    p.add_argument("--port", type=int, default=18080)
    p.add_argument("--startup-timeout", type=int, default=900)
    p.add_argument("--request-timeout", type=int, default=180)
    p.add_argument("--cell", action="append", default=[],
                   help="run named cells only after review/reset; never report full matrix pass")
    p.add_argument("--host-wheel", type=Path)
    p.add_argument("--host-wheel-sha256")
    from lds_host import add_lds_options
    add_lds_options(p)
    p.add_argument("--rocm-host-compat", action="store_true",
                   help="verify the guard-only host wheel; no LDS tiling")
    single = p.add_mutually_exclusive_group()
    single.add_argument("--single-arm", choices=("compat", "active"),
                        help="one unquantized qualification arm after independent reset; never a matched pass")
    single.add_argument("--bf16-arm", choices=("compat", "active"),
                        help="one BF16 cell/arm only, after independent reset; never a matched pass")
    a = p.parse_args()
    require_isolated_runner()
    check_target()
    prepared_env = qualification_env()
    commit = checked_checkout(a.commit)
    require(1 <= a.expected_gpus <= 8 and 1024 <= a.port <= 65535
            and 30 <= a.startup_timeout <= 3600 and 10 <= a.request_timeout <= 600,
            "invalid bounded execution options")
    require(re.fullmatch(r"[0-9a-f]{64}", a.plan_sha256), "sealed plan SHA-256 required")
    plan = read_plan(a.plan, a.expected_gpus, a.plan_sha256)
    for sha in (a.engine_sha256, a.addon_sha256):
        require(re.fullmatch(r"[0-9a-f]{64}", sha), "trusted wheel SHA-256 required")
    available = {c["id"] for c in plan["cells"]}
    require(len(a.cell) == len(set(a.cell)) and set(a.cell) <= available,
            "unknown or duplicate selected cell")
    selected = set(a.cell) or available
    require(bool(a.host_wheel) == bool(a.host_wheel_sha256), "provide host wheel and SHA-256 together")
    if a.host_wheel:
        require(re.fullmatch(r"[0-9a-f]{64}", a.host_wheel_sha256), "trusted host SHA-256 required")
    require(a.host_wheel or not any(set(c["arms"]).intersection(QR_ROUTES)
            for c in plan["cells"] if c["id"] in selected),
            "explicit QR qualification requires approved host wheel and SHA-256")
    if a.rocm_host_compat:
        require(not a.lds_dtype and a.host_wheel and a.cell
                and all(c["profile"] == "qualification" for c in plan["cells"] if c["id"] in selected),
                "guard-only host requires verified wheel and explicit qualification cells")
    if a.lds_dtype:
        from lds_host import validate_lds_cells
        require(a.host_wheel and a.cell, "LDS compatibility requires a verified host wheel and explicit cells")
        validate_lds_cells(a.lds_dtype, [c for c in plan["cells"] if c["id"] in selected], plan["models"])
    selected_arm = select_single_arm(plan, a.cell, a.single_arm, a.bf16_arm)
    output = a.output_dir.expanduser().resolve()
    require(not output.is_relative_to(ROOT), "outputs must be outside source checkout")
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    env = worker_environment(prepared_env, allow_override=a.allow_hsa_override)
    report = {"schema": 1, "commit": commit, "plan_sha256": a.plan_sha256,
              "status": "running", "seed": SEED, "numerical_policy": POLICY,
              "precision_controls": PRECISION_CONTROLS,
              "selected_cells": sorted(selected), "selected_bf16_arm": a.bf16_arm,
              "selected_single_arm": selected_arm,
              "lds_dtype": a.lds_dtype, "rocm_host_compat": a.rocm_host_compat,
              "host_wheel_sha256": a.host_wheel_sha256,
              "gpu_masks": {k: env[k] for k in sorted(MASKS) if k in env},
              "hsa_overrides": {k: v for k, v in env.items() if k.startswith("HSA_OVERRIDE_GFX_VERSION")},
              "wheels": {"engine": a.engine_sha256, "addon": a.addon_sha256},
              "models": {}, "cells": {c["id"]: {"status": "not-tested",
                  "arms": {arm: {"status": "not-tested"} for arm in c["arms"]}}
                  for c in plan["cells"]},
              "unqualified": ["full logits and model recurrent state",
                              "actual native and host routes", "actual graph capture/replay",
                              "BF16 and alternate boards", "performance"]}
    result_file = output / "matrix.json"
    save_json(output / "plan.json", plan)
    save_json(result_file, report)
    try:
        require_idle()
        preflight_dir = output / "preflight"
        preflight_dir.mkdir(mode=0o700)
        local = private_caches(env, preflight_dir)
        argv = [sys.executable, "-I", str(ROOT / "scripts/gpu_qualification_preflight.py"),
                "--engine", str(a.engine.resolve()), "--engine-sha256", a.engine_sha256,
                "--addon", str(a.addon.resolve()), "--addon-sha256", a.addon_sha256,
                "--expected-gpus", str(a.expected_gpus), "--report", str(preflight_dir / "result.json")]
        if a.allow_hsa_override:
            argv.append("--allow-hsa-override")
        if a.host_wheel:
            argv += ["--host-wheel", str(a.host_wheel.resolve()), "--host-wheel-sha256", a.host_wheel_sha256]
        if a.lds_dtype:
            from lds_host import lds_flag
            argv.append(lds_flag(a.lds_dtype))
        if a.rocm_host_compat:
            argv.append("--rocm-host-compat")
        require(run_qualified_worker(argv, env=local, directory=preflight_dir,
                    log=preflight_dir / "preflight.log", timeout=900) == 0,
                "serving preflight failed")
        require_idle()
        hardware = json.loads((preflight_dir / "result.json").read_text())
        require(hardware.get("status") == "passed" and len(hardware["devices"]) == a.expected_gpus
                and len(hardware["native_abi"]) == 10, "incomplete serving preflight")
        report["verified_host"] = hardware.get("verified_host")
        if a.lds_dtype:
            from lds_host import VARIANT
            require(report["verified_host"] and report["verified_host"]["variant"] == VARIANT
                    and report["verified_host"]["lds_dtype"] == a.lds_dtype
                    and report["verified_host"]["wheel_sha256"] == a.host_wheel_sha256
                    and report["verified_host"].get("import_origin_verified") is True,
                    "missing or mismatched LDS host evidence")
        if a.rocm_host_compat:
            from rocm_host import GUARD_VARIANT
            require(report["verified_host"] and report["verified_host"]["variant"] == GUARD_VARIANT
                    and report["verified_host"]["wheel_sha256"] == a.host_wheel_sha256
                    and report["verified_host"].get("import_origin_verified") is True,
                    "missing verified guard-only host evidence")
        save_json(result_file, report)
        # Tokenize in isolated SDK-prepared children after preflight.
        # Use generated directory names, not model labels or user paths.
        tokenizer_dir = output / "tokenizers"
        tokenizer_dir.mkdir(mode=0o700)
        corpora = {}
        used_models = {c["model"] for c in plan["cells"] if c["id"] in selected}
        for name, model in plan["models"].items():
            if name not in used_models:
                continue
            root = verify_model(model)
            corpora[name] = tokenize_corpus(root, CORPUS, env,
                                           tokenizer_dir / f"model-{len(corpora):02d}")
            verify_model(model)
            report["models"][name] = {"fingerprint": model_fingerprint(model),
                                     "prompt_lengths": {n: len(t) for n, t in corpora[name].items()}}
        for cell in plan["cells"]:
            cell_report = report["cells"][cell["id"]]
            if cell["id"] not in selected:
                cell_report["reason"] = "not selected in this run"
                for arm in cell_report["arms"].values():
                    arm["reason"] = "not selected in this run"
                save_json(result_file, report)
                continue
            if cell["tp"] > a.expected_gpus:
                cell_report.update(status="blocked", reason="insufficient reserved GPUs")
                for arm in cell_report["arms"].values():
                    arm.update(status="blocked", reason="insufficient reserved GPUs")
                save_json(result_file, report)
                continue
            peers = hardware["peer_access"]
            if not all(peers[i][j] for i in range(cell["tp"]) for j in range(cell["tp"])):
                cell_report.update(status="blocked", reason="first-visible TP group not peer connected")
                for arm in cell_report["arms"].values():
                    arm.update(status="blocked", reason="first-visible TP group not peer connected")
                save_json(result_file, report)
                continue
            model = plan["models"][cell["model"]]
            # Deterministic truncation shared by every arm, with explicit
            # context accounting. Not a qualification of 262144-token inputs.
            prompts = {name: tokens[:cell["max_len"]-32]
                       for name, tokens in corpora[cell["model"]].items()}
            cell_dir = output / cell["id"]
            cell_dir.mkdir(mode=0o700)
            save_json(cell_dir / "prompt_ids.json", prompts)
            cell_report.update(status="running", requested_dtype=cell.get("dtype", "float16"),
                               prompt_lengths={n: len(t) for n, t in prompts.items()},
                               prompt_ids_sha256=digest(cell_dir / "prompt_ids.json"))
            save_json(result_file, report)
            arms = {}
            for arm in cell["arms"]:
                step = cell_report["arms"][arm]
                if selected_arm and arm != selected_arm:
                    step["reason"] = "single-arm diagnostic; independently reset before counterpart"
                    continue
                step.update(status="running", evidence=f"{cell['id']}/{arm}/result.json")
                save_json(result_file, report)
                try:
                    # Hash before each server and again after its teardown to
                    # detect model drift between arms. No snapshots are changed.
                    verify_model(model)
                    outcome = run_arm(cell, model, arm, prompts, env, cell_dir / arm,
                                      a.port, a.startup_timeout, a.request_timeout,
                                      lds_dtype=a.lds_dtype, rocm_host_compat=a.rocm_host_compat)
                    arms[arm] = outcome["requests"]
                    verify_model(model)
                    step["status"] = outcome["status"]
                    step["result_sha256"] = digest(cell_dir / arm / "result.json")
                    step["self_token_divergences"] = outcome["self_token_divergences"]
                    step["server_log"] = outcome["server_log"]
                    step["ipc"] = f"{cell['id']}/{arm}/ipc.json"
                    if arm in QR_ROUTES:
                        step["qr_route_evidence"] = outcome["qr_route_evidence"]
                    if a.lds_dtype:
                        step["lds_launch_policy_evidence"] = outcome["lds_launch_policy_evidence"]
                        if arm in ("invariant-compat", "invariant-active"):
                            step["invariant_gemm_evidence"] = outcome["invariant_gemm_evidence"]
                except BaseException as exc:
                    step.update(status="failed", error=type(exc).__name__ + ": " + str(exc))
                    cell_report["status"] = "failed"
                    folder = cell_dir / arm
                    evidence_file = folder / "result.json"
                    if evidence_file.is_file():
                        evidence = json.loads(evidence_file.read_text())
                        for field in ("error", "teardown", "teardown_error", "server_log"):
                            if field in evidence:
                                step[field] = evidence[field]
                    if (folder / "ipc.json").is_file():
                        step["ipc"] = f"{cell['id']}/{arm}/ipc.json"
                    if isinstance(exc, StartupExit) and cell.get("dtype") == "bfloat16":
                        # Classify the exact reported F06 signature only. Never
                        # proceed automatically after a failed worker startup.
                        from bf16_qualification import f06_candidate
                        folder = cell_dir / arm
                        evidence = json.loads((folder / "result.json").read_text())
                        candidate = f06_candidate(cell, evidence, folder / "server.log")
                        if candidate:
                            step.update(status="blocked-candidate", blocker=candidate)
                            cell_report["status"] = "blocked-candidate"
                    raise
                finally:
                    save_json(result_file, report)
            if selected_arm:
                cell_report["status"] = ("single-arm-api-passed; matched-not-tested"
                    if cell_report["arms"][selected_arm]["status"] == "api-regression-passed"
                    else "failed")
                save_json(result_file, report)
                continue
            # Batch-invariant host mode is compared only against the matched
            # invariant reference, never against the ordinary host route.
            cell_report["comparisons"] = {arm: compare_pair(arms["compat"], value)
                for arm, value in arms.items() if arm not in
                ("compat", "invariant-compat", "invariant-active")}
            for candidate in sorted(QR_CANDIDATES.intersection(arms)):
                cell_report["comparisons"][candidate + "-vs-qr-reference"] = compare_pair(
                    arms["qr-reference"], arms[candidate])
            if "invariant-active" in arms:
                cell_report["comparisons"]["invariant-active"] = compare_pair(
                    arms["invariant-compat"], arms["invariant-active"], strict=True)
            cell_report["status"] = ("failed" if
                any(c["gate"]["status"] != "passed" for c in cell_report["comparisons"].values())
                or any(s["status"] != "api-regression-passed" for s in cell_report["arms"].values())
                else "api-regression-passed")
            save_json(result_file, report)
        checked_checkout(commit)
        if selected_arm:
            require(report["cells"][a.cell[0]]["status"] == "single-arm-api-passed; matched-not-tested",
                    "single diagnostic arm did not pass")
            report["status"] = ("single-bf16-arm-api-passed; matched-and-dtype-review-required"
                                if a.bf16_arm else "single-arm-api-passed; matched-not-tested")
        else:
            require(all(report["cells"][name]["status"] == "api-regression-passed" for name in selected),
                    "selected matrix contains failed, blocked or untested cells")
            report["status"] = ("api-and-bounded-logprob-gates-passed; full-logit-state-and-route-review-required"
                                if selected == available else
                                "selected-cells-passed; full-matrix-not-tested")
    except BaseException as exc:
        report["status"] = "failed"
        report["error"] = type(exc).__name__ + ": " + str(exc)
        for cell in report["cells"].values():
            if cell["status"] == "not-tested":
                cell.setdefault("reason", "prior failure or aborted run")
            for step in cell["arms"].values():
                if step["status"] == "not-tested":
                    step.setdefault("reason", "prior failure or aborted run")
        raise
    finally:
        save_json(result_file, report)


if __name__ == "__main__":
    main()
