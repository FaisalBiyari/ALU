#!/usr/bin/env python3
"""Test the compiler contract on local host compilers and optionally the active HIP GPU.

This verifies compiler semantics, not end-to-end attention correctness or performance.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import re
import runpy
import shlex
import shutil
import subprocess
import tempfile


def command(args: list[str], *, expect_failure: bool = False, required: str = "") -> dict:
    result = subprocess.run(args, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    ok = result.returncode != 0 if expect_failure else result.returncode == 0
    if required:
        ok = ok and required in result.stdout
    if not ok:
        raise RuntimeError(f"Command did not meet its expected result:\n{shlex.join(args)}\n{result.stdout}")
    return {"command": args, "exit_code": result.returncode,
            "expected_failure": expect_failure, "output": result.stdout, "status": "PASS"}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    root = args.root.resolve()
    report = {"scope": "compiler semantics, not model or distributed qualification", "checks": [], "status": "RUNNING"}
    try:
        policy = runpy.run_path(str(root / "package/alu_build_policy.py"))
        policy["validate_environment"]()
        flags = list(policy["PRECISE_FLAGS"]) + ["-Wall", "-Wextra", "-Werror"]
        source = root / "tests/compiler_hardening/float_contract.cpp"
        candidates = []
        if os.environ.get("CXX"):
            candidates.append(shlex.split(os.environ["CXX"]))
        candidates += [[x] for x in ("g++", "clang++", "c++")]
        compilers, seen = [], set()
        for candidate in candidates:
            executable = shutil.which(candidate[0])
            if executable and (str(Path(executable).resolve()), tuple(candidate[1:])) not in seen:
                seen.add((str(Path(executable).resolve()), tuple(candidate[1:])))
                compilers.append([executable, *candidate[1:]])
        if not compilers:
            raise RuntimeError("No host C++ compiler found; set CXX or install g++/clang++")
        with tempfile.TemporaryDirectory(prefix="alu-compiler-check-") as td:
            tmp = Path(td)
            for index, compiler in enumerate(compilers):
                version = command([*compiler, "--version"])
                report["checks"].append(version)
                exe = tmp / f"host-{index}"
                report["checks"].append(command([*compiler, *flags, str(source), "-o", str(exe)]))
                report["checks"].append(command([str(exe)], required="ALU_HOST_FLOAT_CONTRACT_PASS"))
                # Negative tests require an ALU policy diagnostic, not just any compiler failure.
                for rejected_flags, diagnostic in ((["-std=c++17"], "requires -std=c++20"),
                                                    (["-ffast-math"], "requires NaN/infinity semantics"),
                                                    (["-ffinite-math-only"], "requires NaN/infinity semantics")):
                    report["checks"].append(command([*compiler, *flags, *rejected_flags, "-fsyntax-only", str(source)],
                                                     expect_failure=True, required=diagnostic))
                if "clang" in version["output"].lower():
                    ir = tmp / f"host-{index}.ll"
                    report["checks"].append(command([*compiler, *flags, "-S", "-emit-llvm", str(source), "-o", str(ir)]))
                    text = ir.read_text()
                    forbidden = re.findall(r'\b(?:fadd|fsub|fmul|fdiv|fcmp|call)\s+(?:fast|nnan|ninf)\b|'
                                           r'"(?:no-nans-fp-math|no-infs-fp-math|unsafe-fp-math)"="true"', text)
                    if forbidden:
                        raise RuntimeError(f"Unsafe floating-point assumptions in emitted LLVM IR: {forbidden[:5]}")
                    report["checks"].append({"test": "LLVM IR finite-value assumptions absent", "status": "PASS"})
            if args.gpu:
                import torch
                if not torch.version.hip or not torch.cuda.is_available():
                    raise RuntimeError("--gpu requires active ROCm PyTorch and a visible AMD GPU")
                torch.cuda.set_device(args.device)
                properties = torch.cuda.get_device_properties(args.device)
                arch = getattr(properties, "gcnArchName", "").split(":")[0]
                if not re.fullmatch(r"gfx[0-9a-f]+", arch):
                    raise RuntimeError(f"Unexpected HIP architecture: {arch!r}")
                hipcc = shutil.which("hipcc")
                if not hipcc:
                    raise RuntimeError("hipcc not found; source the same ROCm SDK environment used for the package build")
                report["gpu"] = {"name": properties.name, "arch": arch, "torch": torch.__version__,
                                 "hip": torch.version.hip, "hipcc": str(Path(hipcc).resolve())}
                exe = tmp / "gpu-float-contract"
                report["checks"].append(command([hipcc, *flags, "--offload-arch=" + arch,
                                                 str(root / "tests/compiler_hardening/float_contract.hip"),
                                                 "-o", str(exe)]))
                report["checks"].append(command([str(exe), str(args.device)], required="ALU_GPU_FLOAT_CONTRACT_PASS"))
        report["status"] = "PASS"
    except Exception as exc:
        report["status"] = "FAIL"
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"status": report["status"], "checks": len(report["checks"]),
                          "gpu_requested": args.gpu, "scope": report["scope"]}))


if __name__ == "__main__":
    main()
