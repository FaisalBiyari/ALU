#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Exercise the exact pinned upstream version hook with real SCM on a CPU fixture."""
import argparse
import ast
from contextlib import chdir
from importlib import metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_vllm_host as builder
import lds_host as lds

SETUP_BLOB = "329b7e66455d00e96c718f481a4b129dce2767c6"
SETUP_BYTES = 68095


def version_hook(raw):
    # Never import or execute the full upstream setup.py. Verify its Git
    # object identity, then execute only the reviewed constant and function.
    lds.require(len(raw) == SETUP_BYTES and lds.git_blob(raw) == SETUP_BLOB,
                "unreviewed pinned vLLM setup.py")
    tree = ast.parse(raw, filename="pinned-vllm-setup.py")
    constants = [n for n in tree.body if isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == "VLLM_GIT_DESCRIBE_COMMAND"
                         for t in n.targets)]
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name == "get_vllm_version"]
    lds.require(len(constants) == len(functions) == 1, "version hook inventory mismatch")
    from setuptools_scm import get_version

    # Only hardware identification/backend suffix calculation is simulated.
    # SCM, the pinned version hook, the Git repository and generated version
    # file are real. This is not a ROCm/native build.
    namespace = dict(os=os, get_version=get_version,
                     envs=SimpleNamespace(VLLM_SKIP_VERSION_SUFFIX=False,
                                          VLLM_MAIN_CUDA_VERSION="13.0"),
                     _no_device=lambda: False, _is_cuda=lambda: False,
                     _is_hip=lambda: True, get_rocm_version=lambda: "10.0.0",
                     precompiled_wheel_utils=SimpleNamespace(
                         rocm_version_to_variant=lambda value: "rocm100"))
    exec(compile(ast.Module(body=constants + functions, type_ignores=[]),
                 "pinned-vllm-setup.py", "exec"), namespace)
    return namespace["get_vllm_version"]


def git(*args):
    return subprocess.check_output(
        ["git", "-c", "core.hooksPath=/dev/null", *args], text=True).strip()


def verify(raw):
    from packaging.version import Version

    hook = version_hook(raw)
    base = builder.host_build_environment(builder.clean_env())
    base.update(VLLM_TARGET_DEVICE="rocm", GIT_CONFIG_NOSYSTEM="1",
                GIT_CONFIG_GLOBAL=os.devnull, GIT_TERMINAL_PROMPT="0",
                GIT_ALLOW_PROTOCOL="file")
    fixture_stack = dict(torch_version="2.13.0+rocm10.0.0",
                         torch_distribution_version="2.13.0+rocm10.0.0",
                         hip_version="7.15.26333", cuda_version=None,
                         rocm_core_versions={"core": "10.0.0"})
    with tempfile.TemporaryDirectory(prefix="alu-scm-version-") as directory:
        with chdir(directory), patch.dict(os.environ, base, clear=True):
            git("init", "-q")
            git("config", "user.name", "ALU CPU fixture")
            git("config", "user.email", "fixture@example.invalid")
            git("config", "commit.gpgsign", "false")
            git("config", "tag.gpgsign", "false")
            Path("vllm").mkdir()
            tracked = Path("vllm/host.py")
            tracked.write_text("# original source\n")
            Path(".gitignore").write_text("vllm/_version.py\n")
            git("add", ".gitignore", str(tracked))
            git("commit", "-qm", "local source fixture")
            git("tag", "v0.34.0")
            tag_commit = git("rev-parse", "HEAD")
            clean = hook()
            lds.require(clean == "0.34.0+rocm100"
                        and not git("status", "--porcelain", "--untracked-files=all"),
                        "unexpected clean stock version or source modifications")
            tracked.write_text("# reviewed variant fixture\n")
            dirty = hook()
            lds.require(Version(dirty).is_devrelease
                        and not builder.HOST_VERSION.fullmatch(dirty),
                        "dirty SCM version did not reproduce F-15 rejection")
            build_env, receipt = builder.variant_build_environment(
                base, lds.HOST_COMMIT, fixture_stack)
            lds.require("VLLM_VERSION_OVERRIDE" not in base, "stock environment was relabeled")
            with patch.dict(os.environ, build_env, clear=True):
                corrected = hook()
                lds.require(corrected == receipt["expected_version"],
                            "upstream override did not produce exact variant version")
                version_file = ast.parse(Path("vllm/_version.py").read_bytes())
                strings = [n.value for n in ast.walk(version_file)
                           if isinstance(n, ast.Constant) and isinstance(n.value, str)]
                lds.require(corrected in strings, "generated version file identity mismatch")
            lds.require("VLLM_VERSION_OVERRIDE" not in os.environ
                        and "SETUPTOOLS_SCM_PRETEND_VERSION" not in os.environ,
                        "version override leaked outside scoped build")
            lds.require(git("rev-parse", "refs/tags/v0.34.0^{commit}") == tag_commit
                        and git("status", "--porcelain", "--untracked-files=all") == "M vllm/host.py",
                        "version correction changed the source fixture or tag")
    return {"status": "pinned-version-path-verified", "host_commit": lds.HOST_COMMIT,
            "setup_blob": SETUP_BLOB, "setup_sha256": lds.sha_bytes(raw),
            "setuptools_scm": metadata.version("setuptools-scm"),
            "stock": clean, "dirty": dirty, "corrected": corrected,
            "scope": "real Git/SCM version hook, simulated ROCm stack; no host wheel or GPU qualification"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    with args.source.open("rb") as stream:
        raw = stream.read(SETUP_BYTES + 1)
    print(json.dumps(verify(raw), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
