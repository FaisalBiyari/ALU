#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Strict per-module unittest runner for CPU CI and installed-wheel GPU checks."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests"
GPU_CLASSES = {
    "test_native_validation": "NativeGpuChecks",
    "test_concurrency_gpu": "NativeConcurrencyTests",
}
GPU_FLAGS = {
    "test_native_validation": "ALU_TEST_NATIVE_GPU",
    "test_concurrency_gpu": "ALU_TEST_CONCURRENCY_GPU",
}


def cpu_environment(source=None):
    """Discard operator GPU, routing and loader settings, not their test mocks."""
    source = os.environ if source is None else source
    prefixes = ("ALU_", "HSA_", "HIP_", "ROCR_", "CUDA_", "VLLM_", "NCCL_",
                "PYTHON", "LD_", "DYLD_", "TORCH_", "PYTORCH_", "TRITON_", "PIP_")
    env = {k: v for k, v in source.items() if not k.startswith(prefixes)
           and k not in {"GPU_DEVICE_ORDINAL", "BASH_ENV", "ENV"}}
    env.update(CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="",
               PYTHONNOUSERSITE="1", PIP_CONFIG_FILE=os.devnull,
               PIP_NO_INDEX="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    return env


def flatten(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from flatten(item)
        else:
            yield item


def expected_cpu_skips(suite, module):
    cls = GPU_CLASSES.get(module)
    if not cls:
        return set()
    prefix = module + "." + cls + "."
    return {test.id() for test in flatten(suite) if test.id().startswith(prefix)}


class CountedResult(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.passed = 0

    def addSuccess(self, test):
        super().addSuccess(test)
        self.passed += 1


def summarize(result, expected):
    skipped = {test.id() for test, _ in result.skipped}
    return {
        "run": result.testsRun,
        "passed": result.passed,
        "skipped": len(result.skipped),
        "failures": len(result.failures),
        "errors": len(result.errors),
        "unexpected_skips": sorted(skipped - expected),
        "missing_skips": sorted(expected - skipped),
        "expected_failures": len(result.expectedFailures),
        "unexpected_successes": len(result.unexpectedSuccesses),
        "ok": (result.testsRun > 0 and result.wasSuccessful()
               and skipped == expected and not result.expectedFailures),
    }


def child(module, mode, report):
    if not re.fullmatch(r"test_[A-Za-z0-9_]+", module) or not (TESTS / (module + ".py")).is_file():
        raise ValueError("unknown test module")
    sys.path.insert(0, str(TESTS))
    loader = unittest.TestLoader()
    if mode == "gpu":
        if module not in GPU_CLASSES:
            raise ValueError("not an approved installed-wheel GPU test module")
        # These modules must not inject the source wheel directory. The
        # parent has installed the newly built wheel in a dedicated venv.
        suite = loader.loadTestsFromName(module + "." + GPU_CLASSES[module])
        expected = set()
    else:
        suite = loader.loadTestsFromName(module)
        expected = expected_cpu_skips(suite, module)
        if module in GPU_CLASSES and not expected:
            raise RuntimeError("expected GPU-only test class missing: " + module)
    result = unittest.TextTestRunner(verbosity=2, resultclass=CountedResult).run(suite)
    summary = summarize(result, expected)
    report.write_text(json.dumps(summary), encoding="utf-8")
    if not summary["ok"]:
        print("Test policy failure:", summary, file=sys.stderr)
    return 0 if summary["ok"] else 1


def bounded_run(argv, env, cwd, timeout):
    # Stop descendants too (e.g. a stuck compiler or spawned GPU worker).
    with subprocess.Popen(argv, env=env, cwd=cwd, start_new_session=True) as proc:
        try:
            return proc.wait(timeout=timeout)
        except BaseException:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            raise


def validate_gpu_summary(path):
    data = json.loads(Path(path).read_text())
    if (data.get("ok") is not True or type(data.get("run")) is not int or data["run"] <= 0
            or data.get("passed") != data["run"] or data.get("skipped") != 0
            or data.get("failures") != 0 or data.get("errors") != 0):
        raise RuntimeError("incomplete installed-wheel GPU smoke result")
    return data


def run_gpu_modules(env, output):
    """Retain GPU evidence and stop on the first failure; no orphan sweeps."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from qualification_runtime import run_qualified_worker, save_json, log_evidence
    report = {"status": "running", "modules": {m: {"status": "not-tested"} for m in sorted(GPU_CLASSES)}}
    save_json(output / "qualification.json", report)
    print(f"Private GPU smoke evidence: {output}", flush=True)
    try:
        for module, row in report["modules"].items():
            folder = output / module
            folder.mkdir(mode=0o700)
            result = folder / "result.json"
            log = folder / "worker.log"
            local = dict(env)
            for flag in GPU_FLAGS.values():
                local.pop(flag, None)
            local[GPU_FLAGS[module]] = "1"
            row.update(status="running", exit_code=None)
            save_json(output / "qualification.json", report)
            try:
                row["exit_code"] = run_qualified_worker(
                    [sys.executable, "-I", str(Path(__file__).resolve()), "--mode", "gpu",
                     "--module", module, "--report", str(result)],
                    env=local, directory=folder, log=log, timeout=600)
                if row["exit_code"]:
                    raise RuntimeError(f"{module} exited {row['exit_code']}")
                row["summary"] = validate_gpu_summary(result)
                row["status"] = "passed"
            except BaseException as exc:
                row.update(status="failed", error=type(exc).__name__ + ": " + str(exc))
                raise
            finally:
                row["log"] = log_evidence(log, sealed=row["exit_code"] is not None)
                save_json(output / "qualification.json", report)
        report["status"] = "gpu-smoke-passed"
        return 0
    except BaseException as exc:
        report.update(status="failed", error=type(exc).__name__ + ": " + str(exc))
        for row in report["modules"].values():
            if row["status"] == "not-tested":
                row["reason"] = "previous GPU module failed; reset/review before reuse"
        raise
    finally:
        save_json(output / "qualification.json", report)


def run_modules(mode, env=None):
    if mode != "cpu":
        raise ValueError("GPU modules require the persistent isolated smoke runner")
    env = cpu_environment()
    for flag in GPU_FLAGS.values():
        env.pop(flag, None)
    modules = sorted(p.stem for p in TESTS.glob("test_*.py")) if mode == "cpu" else sorted(GPU_CLASSES)
    if not modules or not set(GPU_CLASSES).issubset(modules):
        raise RuntimeError("missing test modules")
    total = {"run": 0, "passed": 0, "skipped": 0}
    failed = []
    with tempfile.TemporaryDirectory(prefix="alu-ci-") as directory:
        for module in modules:
            report = Path(directory) / (module + ".json")
            local = dict(env)
            if mode == "gpu":
                local[GPU_FLAGS[module]] = "1"
            print(f"\n=== {mode.upper()}: {module} ===", flush=True)
            try:
                status = bounded_run([sys.executable, "-I", str(Path(__file__).resolve()),
                                       "--mode", mode, "--module", module, "--report", str(report)],
                                      env=local, cwd=ROOT, timeout=600 if mode == "gpu" else 180)
                summary = json.loads(report.read_text()) if report.is_file() else {}
                for name in total:
                    total[name] += summary.get(name, 0)
                if status or summary.get("ok") is not True:
                    failed.append(module)
            except (subprocess.TimeoutExpired, OSError, ValueError, TypeError, AttributeError) as exc:
                print(f"{module}: {type(exc).__name__}", file=sys.stderr)
                failed.append(module)
    print(f"\n{mode.upper()} summary: {total}; failed modules={failed}", flush=True)
    if mode == "cpu" and os.environ.get("GITHUB_STEP_SUMMARY"):
        # Publish counts only; no credentials, local host details or privacy findings.
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as output:
            output.write(f"CPU tests: {total['passed']} passed, {total['skipped']} GPU-only skipped; "
                         f"{len(failed)} failed modules.\n")
    return 1 if failed or not total["run"] else 0


ARTIFACT_SUFFIXES = frozenset({
    ".so", ".o", ".a", ".whl", ".dylib", ".dll", ".pyd", ".lib",
    ".obj", ".exe", ".hsaco", ".cubin", ".fatbin",
})


def tracked_source_paths(root):
    """Reject tracked build artifacts even when git add -f bypasses .gitignore."""
    root = Path(root)
    tracked = subprocess.check_output(["git", "ls-files", "--cached", "-z"], cwd=root)
    paths = sorted({os.fsdecode(p) for p in tracked.split(b"\0") if p})
    for rel in paths:
        path = root / rel
        name = path.name.lower()
        if path.suffix.lower() in ARTIFACT_SUFFIXES or ".so." in name:
            raise RuntimeError("tracked compiled artifact in source-only tree: " + rel)
        # Catch renamed ELF objects and static archives, not just suffixes.
        # Never follow tracked symlinks or read directories as files.
        if not path.is_symlink() and path.is_file():
            with path.open("rb") as stream:
                header = stream.read(8)
            if header.startswith(b"\x7fELF") or header in (b"!<arch>\n", b"!<thin>\n"):
                raise RuntimeError("tracked compiled artifact in source-only tree: " + rel)
    return paths


def check_source_tree():
    """Validate the real tracked source and staging inputs without loading GPU code."""
    for rel in tracked_source_paths(ROOT):
        path = ROOT / rel
        if rel.endswith(".py"):
            compile(path.read_bytes(), rel, "exec", dont_inherit=True)
        elif rel.startswith("scripts/") and rel.endswith(".sh") and not rel.startswith("scripts/deprecated/"):
            subprocess.run(["bash", "-n", str(path)], check=True)
    sys.path.insert(0, str(ROOT))
    from alu_build_manifest import stage_engine
    with tempfile.TemporaryDirectory(prefix="alu-ci-stage-") as tmp:
        stage = Path(tmp) / "source"
        stage_engine(ROOT, stage)
        if any(stage.rglob("*.so")):
            raise RuntimeError("native library leaked into source-only stage")
    print("Source-only tracked artifact policy, Python/shell syntax and real source staging passed.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("cpu", "gpu"), default="cpu")
    p.add_argument("--module", help=argparse.SUPPRESS)
    p.add_argument("--report", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--output-dir", type=Path, help="new private GPU smoke evidence directory")
    args = p.parse_args()
    if args.output_dir is not None and (args.mode != "gpu" or args.module or args.report):
        p.error("--output-dir is for the standalone GPU smoke runner")
    gpu_env = None
    if args.mode == "gpu":
        # No GPU import in this process until the verified loader environment
        # was established at interpreter startup (internal child invocation).
        sys.path.insert(0, str(ROOT / "scripts"))
        from alu_deploy import check_target, require_isolated_runner, sdk_env
        require_isolated_runner()
        check_target()
        gpu_env = sdk_env()
        if args.module or args.report:
            if os.getenv("LD_LIBRARY_PATH") != gpu_env["LD_LIBRARY_PATH"]:
                raise RuntimeError("GPU child requires the prepared TheRock loader environment "
                                   "at Python startup; invoke run_ci_tests.py --mode gpu without "
                                   "--module/--report to prepare it")
    if args.module or args.report:
        if not (args.module and args.report):
            p.error("child module and report must be supplied together")
        return child(args.module, args.mode, args.report)
    if args.mode == "gpu":
        os.umask(0o077)
        if args.output_dir is None:
            output = Path(tempfile.mkdtemp(prefix="alu-gpu-smoke-", dir="/tmp"))
        else:
            output = args.output_dir.expanduser().resolve()
            if output.is_relative_to(ROOT):
                p.error("GPU evidence must be outside the source checkout")
            output.mkdir(mode=0o700, parents=True, exist_ok=False)
        return run_gpu_modules(gpu_env, output)
    if args.mode == "cpu":
        if not shutil.which("c++") or not shutil.which("git") or not shutil.which("bash"):
            raise RuntimeError("CPU CI requires Git, Bash and a host C++ compiler")
        import torch
        if torch.version.hip or torch.version.cuda or torch.cuda.is_available():
            raise RuntimeError("CPU CI requires the CPU-only PyTorch distribution")
        check_source_tree()
    return run_modules(args.mode)


if __name__ == "__main__":
    sys.exit(main())
