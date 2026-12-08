#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Opt-in native build/import/GPU smoke checks in a disposable prepared ROCm venv."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alu_deploy import (ROOT, check_target, digest, installed, require,
                        sdk_env, source_versions, require_isolated_runner)
from run_ci_tests import bounded_run


def checked_checkout(expected):
    require(re.fullmatch(r"[0-9a-f]{40}", expected), "full reviewed commit SHA required")
    actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    require(actual == expected, "checkout does not match approved commit")
    require(not subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all"],
                                        cwd=ROOT, text=True).strip(), "require a clean checkout")
    return actual


def qualification_env():
    require_isolated_runner()
    env = sdk_env()
    # No secrets or GitHub credentials are needed by builds or GPU tests.
    for name in list(env):
        if (name.startswith(("GITHUB_", "ACTIONS_", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN",
                             "ALU_", "VLLM_", "TORCHINDUCTOR_", "TRITON_CACHE_DIR"))
                or name == "GH_TOKEN"):
            env.pop(name)
    env.update(ALU_CI_ISOLATED_RUNNER="1",
               PYTORCH_ROCM_ARCH="gfx1030", VLLM_TARGET_DEVICE="rocm", PIP_NO_INDEX="1",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               CARGO_NET_OFFLINE="true", VLLM_NO_USAGE_STATS="1")
    sdk = Path(env["ROCM_HOME"])
    clang = sdk / "lib/llvm/bin"
    require((sdk / "bin/hipcc").is_file() and (clang / "clang++").is_file(),
            "prepared TheRock SDK compiler missing")
    env.update(CC=str(clang / "clang"), CXX=str(clang / "clang++"),
               HIP_CLANG_PATH=str(clang),
               HIP_DEVICE_LIB_PATH=str(sdk.parent / "_rocm_sdk_core/lib/llvm/amdgcn/bitcode"))
    env["PATH"] = os.pathsep.join((str(sdk / "bin"), str(clang),
                                  str(sdk.parent / "_rocm_sdk_core/bin"), env["PATH"]))
    return env


PREFLIGHT = """import sys, torch
sys.path.insert(0, sys.argv[2])
from alu_attn.hardware import probe_hardware
assert torch.version.hip and torch.cuda.is_available(), 'ROCm GPU required'
assert torch.cuda.device_count() >= int(sys.argv[1]), 'not enough visible GPUs'
status = probe_hardware()
assert status.eligible, 'operator-qualified gfx1030 devices required (force alone is insufficient)'
print('ROCm preflight passed; visible GPU count:', torch.cuda.device_count())
"""


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True, help="reviewed full checkout SHA")
    parser.add_argument("--output-dir", type=Path, required=True, help="new private directory outside checkout")
    parser.add_argument("--qr-tp", choices=(0, 2, 4), type=int, default=0,
                        help="0: no distributed test; 2 or 4: qualified directly connected local GPU clique")
    parser.add_argument("--max-jobs", type=int, default=4)
    args = parser.parse_args()
    require_isolated_runner()
    check_target()
    # Resolve the prepared SDK before checkout inspection or output creation.
    env = qualification_env()
    require(1 <= args.max_jobs <= 32, "MAX_JOBS must be in 1..32")
    require(installed("alu-attn") is None and installed("alu-qwen3827") is None,
            "provide a new disposable host venv with no ALU installed")
    commit = checked_checkout(args.commit)
    output = args.output_dir.expanduser().resolve()
    require(not output.is_relative_to(ROOT), "qualification outputs must be outside checkout")
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    env["MAX_JOBS"] = str(args.max_jobs)
    report = {"commit": commit, "python": sys.version.split()[0],
              "stack": {name: installed(name) for name in ("torch", "triton", "rocm", "vllm")},
              "qr_tp": args.qr_tp, "steps": {}, "status": "failed"}
    def save():
        (output / "qualification.json").write_text(json.dumps(report, indent=2) + "\n")
    def step(name, argv, extra_env=None, timeout=600):
        print(f"\n=== {name} ===", flush=True)
        report["steps"][name] = "running"
        save()
        try:
            status = bounded_run(argv, env if extra_env is None else extra_env, "/", timeout)
            if status:
                raise subprocess.CalledProcessError(status, argv)
        except BaseException:
            report["steps"][name] = "failed"
            raise
        report["steps"][name] = "passed"
        save()
    def py(script, *arguments):
        return [sys.executable, "-I", str(ROOT / "scripts" / script), *map(str, arguments)]
    try:
        # Keep compiler and JIT caches inside this qualification run.
        for name, leaf in (("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("TRITON_CACHE_DIR", "triton"), ("VLLM_CACHE_ROOT", "vllm")):
            directory = output / leaf
            directory.mkdir(mode=0o700)
            env[name] = str(directory)
        step("hardware preflight", [sys.executable, "-I", "-c", PREFLIGHT, str(max(1, args.qr_tp)), str(ROOT / "wheel")])
        step("dependency check", [sys.executable, "-I", "-m", "pip", "--isolated", "check"])
        wheels = output / "wheels"
        step("clean engine build", py("build_engine_wheel.py", "--output-dir", wheels), timeout=7200)
        step("clean add-on build", py("build_addon_wheel.py", "--output-dir", wheels))
        engine_version, addon_version = source_versions()
        engine = wheels / f"alu_attn-{engine_version}-cp312-cp312-linux_x86_64.whl"
        addon = wheels / f"alu_qwen3827-{addon_version}-py3-none-any.whl"
        require(set(wheels.glob("*.whl")) == {engine, addon}, "wrong fresh wheel inventory")
        build_report = engine.with_suffix(".build.json")
        evidence = json.loads(build_report.read_text(encoding="utf-8"))
        report["wheel_sha256"] = {p.name: digest(p) for p in (engine, addon)}
        require(evidence["wheel"] == engine.name and evidence["wheel_sha256"] == report["wheel_sha256"][engine.name],
                "clean-build report and engine wheel disagree")
        report["native_source_identity"] = evidence["native_source_identity"]
        report["native_members"] = evidence["native_members"]
        save()
        step("verified local installation", py("alu_deploy.py", "install",
             "--engine", engine, "--engine-sha256", report["wheel_sha256"][engine.name],
             "--addon", addon, "--addon-sha256", report["wheel_sha256"][addon.name]))
        step("installed ABI and GPU count", [sys.executable, "-I", "-c",
             "import sys, os; sys.path.insert(0, sys.argv[1]); from alu_deploy import verify_installed; verify_installed(dict(os.environ), tp=int(sys.argv[2]))",
             str(ROOT / "scripts"), str(max(1, args.qr_tp))])
        # The runner selects only the installed-wheel GPU test classes, never
        # CPU tests that add source modules to sys.path.
        step("native and concurrency GPU smoke", py("run_ci_tests.py", "--mode", "gpu"), timeout=1300)
        if args.qr_tp:
            for reverse in ("0", "1"):
                qr_env = dict(env, ALU_TEST_QR_GPU="1", ALU_QR_TEST_REVERSE=reverse,
                              ALU_QR_SERIALIZED_GRAPH="0", VLLM_BATCH_INVARIANT="0")
                step(f"QuickReduce TP{args.qr_tp} reverse={reverse}",
                     [sys.executable, "-I",
                      "-m", "torch.distributed.run", "--standalone",
                      f"--nproc-per-node={args.qr_tp}", str(ROOT / "tests/quickreduce_gpu_smoke.py")],
                     qr_env, timeout=300)
        else:
            report["steps"]["QuickReduce"] = "not requested"
        report["status"] = "smoke-passed"
        print("Native smoke checks passed; full vLLM serving/correctness/performance qualification remains pending.")
    finally:
        save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
