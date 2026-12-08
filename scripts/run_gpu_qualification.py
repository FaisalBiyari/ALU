#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Correction 16: isolated, fail-closed native GPU correctness qualification.

Use reviewed local wheel artifacts and a dedicated compatible installed venv.
This does not install packages, start a serving process or publish results.
"""
import argparse
import ast
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alu_deploy import ROOT, check_target, digest, require, require_isolated_runner
from run_rocm_ci import checked_checkout, qualification_env
from qualification_runtime import (private_caches, recoverable_numerical_failure,
                                   require_idle, run_qualified_worker, save_json)

CASES = ("dense", "backward", "varlen", "paged", "paged_graph", "bf16_policy",
         "gdn_decode", "gdn_prefill", "gemm", "w4a16", "norm_act")
MASKS = {"ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"}
SAFE_ENV = {"PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "TZ", "TMPDIR",
            "ROCM_HOME", "ROCM_PATH", "HIP_PATH", "HIP_CLANG_PATH", "HIP_DEVICE_LIB_PATH",
            "LD_LIBRARY_PATH", "CC", "CXX", "PYTORCH_ROCM_ARCH", "VLLM_TARGET_DEVICE",
            "PIP_NO_INDEX", "PIP_CONFIG_FILE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE",
            "CARGO_NET_OFFLINE", "VLLM_NO_USAGE_STATS", "PYTHONNOUSERSITE", "PYTHONUNBUFFERED",
            "HF_HUB_DISABLE_TELEMETRY", "DO_NOT_TRACK"}


def worker_environment(source, *, allow_override):
    # Keep only the prepared runtime settings and the operator's GPU masks.
    # In particular, do not inherit ALU force/disable, compiler tuning or
    # credentials from a shell that previously ran a production server.
    result = {k: v for k, v in source.items() if k in SAFE_ENV or k in MASKS}
    overrides = {k: v for k, v in source.items()
                 if k == "HSA_OVERRIDE_GFX_VERSION" or k.startswith("HSA_OVERRIDE_GFX_VERSION_")}
    require(allow_override or not any(v.strip() for v in overrides.values()),
            "HSA override requires explicit --allow-hsa-override")
    if allow_override:
        require(all(not v.strip() or v.strip() == "10.3.0" for v in overrides.values()),
                "qualification permits only gfx1030 HSA compatibility overrides")
        result.update(overrides)
    if source.get("ALU_CI_ISOLATED_RUNNER") == "1":
        result["ALU_CI_ISOLATED_RUNNER"] = "1"
    from qualification_policy import PRECISION_CONTROLS
    result.update(PRECISION_CONTROLS)
    result.update(ALU_C16_WORKER="1",
                  OMP_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false",
                  VLLM_SERVER_DEV_MODE="0", VLLM_ALLOW_INSECURE_SERIALIZATION="0")
    return result


def read_cases(path):
    module = ast.parse(Path(path).read_text(encoding="utf-8"))
    values = [ast.literal_eval(node.value) for node in module.body
              if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and
                 t.id == "CASES" for t in node.targets)]
    require(values == [CASES], "worker case inventory differs from runner")
    return CASES


def validate_checks(checks):
    require(isinstance(checks, list), "invalid check inventory")
    for item in checks:
        require(isinstance(item.get("label"), str) and bool(item["label"])
                and item.get("passed") is True, "failed contract check")


def validate_evidence(path, case, device):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    require(data["schema"] == 1 and data["case"] == case and type(data["device"]) is int
            and data["device"] == device and data["seed"] == 160034
            and data["status"] == "passed", "missing or unsuccessful case report")
    comparisons, checks = data["comparisons"], data["checks"]
    require(isinstance(comparisons, list) and bool(comparisons), "empty numerical evidence")
    validate_checks(checks)
    for item in comparisons:
        require(isinstance(item.get("label"), str) and bool(item["label"])
                and item.get("passed") is True and item.get("dtype") == item.get("expected_dtype")
                and isinstance(item.get("dtype"), str), "failed numerical comparison or dtype mismatch")
        require(all(type(item.get(key)) is int and item[key] == 0 for key in
                    ("actual_nonfinite", "reference_nonfinite", "outside_tolerance")),
                "failed numerical comparison counts")
        require(all(type(item.get(key)) in (int, float) and math.isfinite(item[key])
                    and item[key] >= 0 for key in
                    ("atol", "rtol", "max_abs", "max_rel_floor_1e-12")),
                "invalid numerical metrics")
        require(isinstance(item.get("shape"), list)
                and all(type(x) is int and x > 0 for x in item["shape"]), "invalid tensor shape")
    labels = [item["label"] for item in comparisons + checks]
    require(len(labels) == len(set(labels)), "duplicate evidence labels")
    return {"comparisons": len(comparisons), "checks": len(checks)}


def validate_policy(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    require(data.get("status") == "passed" and len(data.get("checks", ())) >= 100,
            "incomplete policy probe")
    validate_checks(data["checks"])
    return {"evidence": Path(path).name, "checks": len(data["checks"])}


def validate_qr_evidence(path, tp, reverse, graph, peer, extended=False):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    require(data.get("schema") == 1 and data.get("status") == "passed"
            and data.get("world") == tp and data.get("seed") == 160034,
            "incomplete QuickReduce evidence")
    ranks = data.get("rank_receipts")
    require(isinstance(ranks, list) and len(ranks) == tp, "missing QuickReduce rank receipt")
    for rank, item in enumerate(ranks):
        require(item.get("rank") == rank
                and item.get("visible_ordinal") == (tp-1-rank if reverse else rank)
                and item.get("route") == ("experimental-peer" if peer else "host-clique")
                and isinstance(item.get("pci_identity"), str) and bool(item["pci_identity"])
                and item.get("peer_probe_rounds") == (4 if peer else 0)
                and item.get("graph_probe_rounds") == (4 if peer and graph else 0)
                and item.get("exact_cases") == 24 and item.get("fractional_cases") == 6
                and item.get("graph_checks") == (10 if graph else 0)
                and item.get("disable_rejected") is True and item.get("mixed_policy_rejected") is True
                and (item.get("default_route") in ("host-clique", "rejected") if peer
                     else item.get("default_route") is None),
                "unexpected QuickReduce rank route or incomplete test inventory")
    require(data.get("extended", False) is extended, "QR extended qualification scope differs")
    if extended:
        for item in ranks:
            require(item.get("stress_checks") == 256 and
                    item.get("graph_stress_checks") == (128 if graph else 0) and
                    item.get("rollback_checks") == ["post-export", "post-bind"] and
                    all(item.get(k) is True for k in ("wrong_current_device_checked",
                        "wrong_tensor_device_rejected", "recovery_checked")),
                    "incomplete extended QR stress/rollback/device evidence")
    require(len({item["pci_identity"] for item in ranks}) == tp, "duplicate physical GPU receipts")
    require(len({item["default_route"] for item in ranks}) == 1, "default route disagreement")
    unit = 2.0 ** -11
    require(data.get("rounding_unit") == unit
            and data.get("forward_error_gamma") == (tp-1)*unit/(1-(tp-1)*unit),
            "unexpected FP16 reference error bound policy")
    fractional = data.get("fractional")
    require(isinstance(fractional, list) and [x.get("elements") for x in fractional]
            == [8, 8200, 16384, 16392, 65544, 163840], "missing fractional evidence")
    for item in fractional:
        require(all(type(item.get(k)) in (float, int) and math.isfinite(item[k])
                    and item[k] >= 0 for k in ("native_max_abs", "rccl_max_abs",
                    "native_rccl_max_abs", "max_bound"))
                and item["native_max_abs"] <= item["max_bound"]
                and item["rccl_max_abs"] <= item["max_bound"], "invalid QR numerical evidence")
    timing = data.get("latency_observations")
    require(isinstance(timing, list) and [x.get("elements") for x in timing]
            == [5120, 16384, 32768, 163840], "missing QR latency observations")
    for item in timing:
        pairs = item.get("rank_samples_us")
        require(isinstance(pairs, list) and len(pairs) == tp and all(
            isinstance(pair, list) and len(pair) == 2 and all(
                type(v) in (float, int) and math.isfinite(v) and v > 0 for v in pair)
            for pair in pairs), "invalid per-rank latency observations")
    return {"route": ranks[0]["route"], "ranks": tp, "exact_cases": 24,
            "fractional_cases": 6, "graph_checks": 10 if graph else 0,
            "extended": extended, "stress_checks": 256 if extended else 0,
            "graph_stress_checks": 128 if extended and graph else 0,
            "evidence": Path(path).name}


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--commit", required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--engine-sha256", required=True)
    p.add_argument("--addon", type=Path, required=True)
    p.add_argument("--addon-sha256", required=True)
    p.add_argument("--host-wheel", type=Path)
    p.add_argument("--host-wheel-sha256")
    p.add_argument("--rocm-host-compat", action="store_true",
                   help="qualify the exact guard-only host variant")
    p.add_argument("--expected-gpus", type=int, required=True)
    p.add_argument("--allow-hsa-override", action="store_true")
    p.add_argument("--qr-tp", type=int, choices=(2, 4), action="append", default=[])
    p.add_argument("--qr-peer-link", action="store_true",
                   help="explicit experimental PCIe/peer-link route; isolated qualification only")
    p.add_argument("--qr-extended", action="store_true",
                   help="add queued payload/replay stress and real lifecycle rollback controls")
    p.add_argument("--qr-serialized-graph", action="store_true",
                   help="also qualify explicitly serialized QuickReduce graph replay")
    p.add_argument("--case-timeout", type=int, default=600,
                   help="per-native-case deadline in seconds (60..1800)")
    p.add_argument("--keep-going", action="store_true",
                   help="continue only after recorded finite numerical mismatch and clean idle check")
    a = p.parse_args()
    require_isolated_runner()
    check_target()
    prepared_env = qualification_env()
    commit = checked_checkout(a.commit)
    require(1 <= a.expected_gpus <= 8, "reserve 1..8 visible GPUs")
    require(60 <= a.case_timeout <= 1800, "case timeout must be in 60..1800 seconds")
    require(len(set(a.qr_tp)) == len(a.qr_tp) and all(tp <= a.expected_gpus for tp in a.qr_tp),
            "invalid requested QuickReduce clique sizes")
    require(not (a.qr_serialized_graph or a.qr_peer_link or a.qr_extended) or bool(a.qr_tp), "QR opt-in requires --qr-tp")
    require(bool(a.host_wheel) == bool(a.host_wheel_sha256) and (not (a.qr_peer_link or a.rocm_host_compat) or a.host_wheel),
            "experimental peer-link qualification requires approved host wheel and SHA-256")
    cases = read_cases(ROOT / "tests/gpu_correctness.py")
    output = a.output_dir.expanduser().resolve()
    require(not output.is_relative_to(ROOT), "outputs must be outside source checkout")
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    env = worker_environment(prepared_env, allow_override=a.allow_hsa_override)
    # Predeclare the entire requested inventory, including never-started steps.
    plan = ["pip-check", "preflight", "entrypoints", "master-disabled", "compat-only", "hardware-policy"]
    plan += [f"gpu{device}-{case}" for device in range(a.expected_gpus) for case in cases]
    plan += ["regression-test_native_validation", "regression-test_concurrency_gpu"]
    plan += [f"qr-tp{tp}-reverse{reverse}-graph{graph}" for tp in sorted(a.qr_tp)
             for reverse in ("0", "1")
             for graph in (("0", "1") if a.qr_serialized_graph else ("0",))]
    report = {"schema": 2, "commit": commit, "status": "running", "keep_going": a.keep_going,
              "expected_gpus": a.expected_gpus, "qr_tp": sorted(a.qr_tp),
              "case_timeout_seconds": a.case_timeout,
              "qr_serialized_graph_requested": a.qr_serialized_graph,
              "qr_peer_link_requested": a.qr_peer_link, "qr_extended_requested": a.qr_extended,
              "rocm_host_compat": a.rocm_host_compat,
              "python": sys.version.split()[0],
              "gpu_masks": {k: env[k] for k in sorted(MASKS) if k in env},
              "hsa_overrides": {k: v for k, v in env.items() if k.startswith("HSA_OVERRIDE_GFX_VERSION")},
              "wheels": {}, "steps": {name: {"status": "not-tested"} for name in plan}, "unqualified": [
                  "full vLLM serving, model logits and state equivalence",
                  "native BF16 backward, paged/cache decode and unbounded narrowing",
                  "BF16 host serving and actual resolved dtype/route evidence",
                  "legacy fused GDN convolution path",
                  "host TP8/BF16 collectives",
                  "cross-device graph/concurrency and external installation"]}
    if not a.qr_serialized_graph:
        report["unqualified"].append("QuickReduce serialized graph opt-in")
    if not a.qr_tp:
        report["unqualified"].append("standalone distributed QuickReduce")
    if not a.qr_peer_link:
        report["unqualified"].append("experimental peer-link QuickReduce")
    if not a.qr_extended:
        report["unqualified"].append("extended QuickReduce queued stress and lifecycle rollback")
    report["unqualified"].append("actual mid-import HIP fault/lost-rank and restricted-visibility qualification")
    def save():
        save_json(output / "qualification.json", report)

    def run_step(name, argv, *, local=None, timeout=600, validator=None, numeric_case=None):
        log = output / (name + ".log")
        step = report["steps"][name]
        step.update(status="running", log=log.name, argv=argv)
        if numeric_case:
            step["evidence"] = numeric_case[0].name
        save()
        print("=== " + name + " ===", flush=True)
        start = time.monotonic()
        try:
            cache_dir = output / (name + "-cache")
            cache_dir.mkdir(mode=0o700)
            worker = private_caches(env if local is None else local, cache_dir)
            status = run_qualified_worker(argv, env=worker, directory=cache_dir,
                                          log=log, timeout=timeout)
            step["exit_code"] = status
            if status and a.keep_going and numeric_case and recoverable_numerical_failure(
                    *numeric_case, status):
                step.update(status="failed", error="finite numerical mismatch; clean group and KFD idle",
                            continued=True)
                return
            require(status == 0, f"{name} exited {status}; see private log")
            result = validator() if validator else {}
            step.update(status="passed", **result)
        except BaseException as exc:
            step.update(status="failed", error=type(exc).__name__ + ": " + str(exc))
            raise
        finally:
            step["elapsed_seconds"] = round(time.monotonic() - start, 3)
            save()

    def py(path, *args):
        return [sys.executable, "-I", str(ROOT / path), *map(str, args)]

    save()
    try:
        wheels = output / "input-wheels"
        wheels.mkdir(mode=0o700)
        staged = {}
        for kind, path, sha in (("engine", a.engine, a.engine_sha256), ("addon", a.addon, a.addon_sha256)):
            require(re.fullmatch(r"[0-9a-f]{64}", sha), "trusted lowercase SHA-256 required")
            target = wheels / path.name
            with path.open("rb") as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst)
            require(digest(target) == sha, f"{kind} wheel digest mismatch")
            staged[kind] = target
            report["wheels"][kind] = {"name": target.name, "sha256": sha}
        save()
        run_step("pip-check", [sys.executable, "-I", "-m", "pip", "--isolated", "check"])
        preflight = output / "preflight.json"
        command = py("scripts/gpu_qualification_preflight.py",
                     "--engine", staged["engine"], "--engine-sha256", a.engine_sha256,
                     "--addon", staged["addon"], "--addon-sha256", a.addon_sha256,
                     "--expected-gpus", a.expected_gpus, "--report", preflight)
        if a.allow_hsa_override:
            command.append("--allow-hsa-override")
        if a.host_wheel:
            host = a.host_wheel.resolve(strict=True)
            require(re.fullmatch(r"[0-9a-f]{64}", a.host_wheel_sha256)
                    and digest(host) == a.host_wheel_sha256, "approved host wheel digest mismatch")
            command += ["--host-wheel", str(host), "--host-wheel-sha256", a.host_wheel_sha256]
            report["wheels"]["host"] = {"name": host.name, "sha256": a.host_wheel_sha256}
            save()
        if a.rocm_host_compat:
            command.append("--rocm-host-compat")
        run_step("preflight", command)
        hardware = json.loads(preflight.read_text())
        require(hardware["status"] == "passed" and len(hardware["native_abi"]) == 10
                and len(hardware["devices"]) == a.expected_gpus, "incomplete preflight")
        if a.host_wheel:
            from rocm_host import GUARD_VARIANT
            verified = hardware.get("verified_host") or {}
            require(verified.get("wheel_sha256") == a.host_wheel_sha256 and
                    verified.get("variant") == (GUARD_VARIANT if a.rocm_host_compat else "pinned-stock-preimages") and
                    (not a.rocm_host_compat or verified.get("import_origin_verified") is True),
                    "missing verified requested native host variant")
            report["verified_host"] = verified
        report["hardware_report"] = preflight.name
        save()
        run_step("entrypoints", py("scripts/check_installed_plugins.py", "--expect-platform", "active"))
        run_step("master-disabled", py("scripts/check_installed_plugins.py", "--expect-platform", "inactive"),
                 local=dict(env, ALU_DISABLE="1", ALU_FORCE="1"))
        run_step("compat-only", py("scripts/check_installed_plugins.py", "--expect-platform", "active"),
                 local=dict(env, ALU_PLATFORM_COMPAT_ONLY="1", ALU_FORCE="1"))
        policy = output / "policy.json"
        run_step("hardware-policy", py("tests/gpu_policy_probe.py", "--report", policy),
                 validator=lambda: validate_policy(policy))
        for device in range(a.expected_gpus):
            for case in cases:
                name = f"gpu{device}-{case}"
                evidence = output / (name + ".json")
                run_step(name, py("tests/gpu_correctness.py", "--case", case,
                                  "--device", device, "--report", evidence),
                         timeout=a.case_timeout, numeric_case=(evidence, case, device),
                         validator=lambda: {"evidence": evidence.name,
                             **validate_evidence(evidence, case, device)})
        # Re-run the eight Correction 15 regression tests in addition to the
        # new reference-based suite; they exercise rejection/stream contracts.
        for module, flag in (("test_native_validation", "ALU_TEST_NATIVE_GPU"),
                             ("test_concurrency_gpu", "ALU_TEST_CONCURRENCY_GPU")):
            evidence = output / (module + ".json")
            def validate_smoke():
                data = json.loads(evidence.read_text())
                require(data.get("ok") is True and data.get("run") == 4
                        and data.get("passed") == 4 and data.get("skipped") == 0,
                        "incomplete native smoke result")
                return {"evidence": evidence.name, "passed": 4}
            run_step("regression-" + module,
                     py("scripts/run_ci_tests.py", "--mode", "gpu", "--module", module,
                        "--report", evidence), local=dict(env, **{flag: "1"}), validator=validate_smoke)
        for tp in sorted(a.qr_tp):
            peers = hardware["peer_access"]
            require(all(peers[i][j] for i in range(tp) for j in range(tp)),
                    f"requested TP{tp} first-visible clique lacks peer access")
            for reverse in ("0", "1"):
                for graph in (("0", "1") if a.qr_serialized_graph else ("0",)):
                    name = f"qr-tp{tp}-reverse{reverse}-graph{graph}"
                    evidence = output / (name + ".json")
                    peer = "1" if a.qr_peer_link else "0"
                    run_step(name,
                             [sys.executable, "-I", "-m", "torch.distributed.run", "--standalone",
                              f"--nproc-per-node={tp}", str(ROOT / "tests/quickreduce_gpu_smoke.py")],
                             local=dict(env, ALU_TEST_QR_GPU="1", ALU_QR_TEST_REVERSE=reverse,
                                        ALU_QR_SERIALIZED_GRAPH=graph, ALU_QR_TEST_GRAPH=graph,
                                        ALU_QR_ALLOW_PCIE=peer, ALU_QR_TEST_PEER=peer,
                                        ALU_QR_TEST_EXTENDED="1" if a.qr_extended else "0",
                                        ALU_QR_REPORT=str(evidence), VLLM_BATCH_INVARIANT="0"),
                             validator=lambda: validate_qr_evidence(evidence, tp, reverse == "1",
                                                                   graph == "1", a.qr_peer_link, a.qr_extended),
                             timeout=a.case_timeout)
        require(all(step["status"] == "passed" for step in report["steps"].values()),
                "one or more planned qualification steps failed or did not run")
        checked_checkout(commit)
        report["status"] = "native-correctness-passed"
        print("Native correctness passed for the reserved visible devices and requested QR cliques.")
        print("Full serving and release acceptance are separate; see docs/GPU_QUALIFICATION.md.")
    except BaseException as exc:
        report["status"] = "failed"
        report["error"] = type(exc).__name__ + ": " + str(exc)
        for step in report["steps"].values():
            if step["status"] == "not-tested":
                step["reason"] = "prior qualification gate failed or run aborted"
        print("Qualification failed; preserve evidence and reset isolated worker before reuse.", file=sys.stderr)
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
