#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Build vLLM 0.34.0 from a pinned local Git object in a prepared ROCm venv."""
import argparse
import json
from importlib import metadata
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alu_deploy import (HOST_VERSION, REVISION, check_target, clean_env,
                        digest, installed, pip, require, run, sdk_env)
from lds_host import HOST_COMMIT

HOST_TREE = "b7622e5f8a0560d6eb8ce72536b2fdf0c2614993"


def git(args, env, cwd="/"):
    return subprocess.check_output(["git", "-c", "core.hooksPath=/dev/null", *args],
                                   env=env, cwd=cwd, text=True).strip()


# This is a build-only boundary, not a change to serving/ALU environment policy.
# A caller must not select a version, precompiled binary, or unreviewed source
# for a recipe that promises to build the exact local checkout.
_BUILD_SWITCHES = frozenset({
    "VLLM_USE_PRECOMPILED", "VLLM_USE_PRECOMPILED_RUST",
    "VLLM_SKIP_VERSION_SUFFIX", "VLLM_SKIP_PRECOMPILED_VERSION_SUFFIX",
    "VLLM_DOCKER_BUILD_CONTEXT",
})
_BUILD_OVERRIDES = frozenset({
    "VLLM_VERSION_OVERRIDE", "VLLM_MAIN_CUDA_VERSION",
    "CMAKE_ARGS", "CMAKE_TOOLCHAIN_FILE",
})


def host_build_environment(source):
    """Refuse inherited identity/source overrides; preserve SDK controls."""
    def controlled(name):
        return (name in _BUILD_SWITCHES or name in _BUILD_OVERRIDES
                or name.startswith(("SETUPTOOLS_SCM_", "VLLM_PRECOMPILED_", "FETCHCONTENT_"))
                or (name.startswith("VLLM_") and name.endswith(("_SRC_DIR", "_SOURCE_DIR"))))

    rejected = sorted(name for name, value in source.items()
                      if controlled(name) and value
                      and not (name in _BUILD_SWITCHES
                               and value.strip().lower() in ("0", "false")))
    require(not rejected, "unset inherited host build overrides: " + ", ".join(rejected))
    return {name: value for name, value in source.items() if not controlled(name)}


# Use the ROCm core API used by pinned vLLM setup.py, not the HIP API version
# (which has different numbering). Check actual PyTorch backend and package
# identity in the same isolated SDK loader environment as the build.
_STACK_PROBE = r"""
import ctypes
from importlib import metadata
import json
import os
from pathlib import Path
import torch
import triton

devel = Path(os.environ["ROCM_HOME"]).resolve(strict=True)
core = (devel.parent / "_rocm_sdk_core").resolve(strict=True)
versions = {}
for label, root in (("devel", devel), ("core", core)):
    path = root / "lib/librocm-core.so"
    if not path.is_file():
        continue
    if not path.resolve().is_relative_to(devel.parent):
        raise RuntimeError("ROCm core library outside SDK environment")
    library = ctypes.CDLL(str(path))
    query = library.getROCmVersion
    query.restype = ctypes.c_uint32
    query.argtypes = [ctypes.POINTER(ctypes.c_uint32)] * 3
    values = [ctypes.c_uint32() for _ in range(3)]
    if query(*(ctypes.byref(value) for value in values)) != 0:
        raise RuntimeError("ROCm core version query failed")
    versions[label] = ".".join(str(value.value) for value in values)
print(json.dumps(dict(torch_version=str(torch.__version__),
                      torch_distribution_version=metadata.version("torch"),
                      triton_version=str(triton.__version__),
                      triton_distribution_version=metadata.version("triton"),
                      hip_version=torch.version.hip, cuda_version=torch.version.cuda,
                      rocm_core_versions=versions)))
"""


def probe_variant_stack(env):
    """Read SDK/runtime identity without launching a GPU workload."""
    return json.loads(subprocess.check_output(
        [sys.executable, "-I", "-c", _STACK_PROBE], env=env, cwd="/", text=True))


def variant_build_environment(env, commit, stack):
    """Only the reviewed ROCm 10.0.0 variant recipe may override SCM."""
    from lds_host import HOST_COMMIT
    from packaging.version import Version

    require(commit == HOST_COMMIT, "version override requires exact reviewed host source")
    require(env.get("VLLM_TARGET_DEVICE") == "rocm", "variant build requires ROCm target")
    build_env = host_build_environment(env)
    require(isinstance(stack, dict), "invalid ROCm identity probe")
    torch_version = stack.get("torch_version")
    hip_version = stack.get("hip_version")
    core_versions = stack.get("rocm_core_versions")
    require(isinstance(torch_version, str)
            and torch_version == stack.get("torch_distribution_version")
            and Version(torch_version).local == "rocm10.0.0"
            and isinstance(hip_version, str) and bool(hip_version.strip())
            and "cuda_version" in stack and stack["cuda_version"] is None,
            "variant recipe requires matching ROCm 10.0.0 PyTorch distribution and import")
    require(isinstance(core_versions, dict) and bool(core_versions)
            and set(core_versions) <= {"devel", "core"}
            and set(core_versions.values()) == {"10.0.0"},
            "variant recipe requires verified ROCm 10.0.0 SDK core version")
    # The pinned upstream override bypasses automatic backend suffix addition.
    # Supply the complete label, including the verified backend and source.
    version = f"0.34.0+g{commit[:9]}.rocm100"
    build_env["VLLM_VERSION_OVERRIDE"] = version
    receipt = {"method": "pinned-upstream-override-v1",
               "expected_version": version, "host_commit": commit,
               "target_device": "rocm", "stack": stack}
    return build_env, receipt


def validate_lock(text):
    """Restrict the offline lock to exact requirements and SHA-256 hashes."""
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name
    from packaging.version import Version

    seen = set()
    result = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = re.fullmatch(r"(\S+)((?:\s+--hash=sha256:[0-9a-fA-F]{64})+)", line)
        require(match is not None, "lock requires one exact pin and SHA-256 hash(es) per line")
        req = Requirement(match[1])
        specs = list(req.specifier)
        require(req.url is None and req.marker is None and len(specs) == 1
                and specs[0].operator == "==" and "*" not in specs[0].version,
                "lock must contain exact versions, no URLs, markers or nested options")
        Version(specs[0].version)
        name = canonicalize_name(req.name)
        require(name not in seen and name not in ("vllm", "alu-attn", "alu-qwen3827"),
                "duplicate or disallowed lock package")
        seen.add(name)
        result.append(line)
    require(result, "empty dependency lock")
    return "\n".join(result) + "\n"


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True,
                        help="trusted local vLLM Git repository, including the v0.34.0 tag")
    parser.add_argument("--commit", required=True,
                        help="independently verified full v0.34.0 commit SHA")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-jobs", type=int, default=8)
    parser.add_argument("--gpu-arch", default="gfx1030")
    parser.add_argument("--wheelhouse", type=Path)
    parser.add_argument("--lock", type=Path,
                        help="operator-reviewed full transitive hash lock; optional if venv prepared")
    from lds_host import add_lds_options
    add_lds_options(parser)
    parser.add_argument("--rocm-host-compat", action="store_true",
                        help="build pinned host with CUDA-only warmup and large-head guards, without LDS tuning")
    parser.add_argument("--install", action="store_true",
                        help="also install the newly built wheel, without dependency resolution")
    args = parser.parse_args()
    try:
        check_target(require_host=False)
        require(installed("vllm") is None and installed("alu-attn") is None
                and installed("alu-qwen3827") is None, "build in a dedicated venv without vLLM or ALU")
        require(REVISION.fullmatch(args.commit), "full 40-hex source commit required")
        require(re.fullmatch(r"gfx[0-9a-f]+", args.gpu_arch), "invalid GPU architecture")
        require(1 <= args.max_jobs <= 256, "invalid MAX_JOBS")
        require(bool(args.wheelhouse) == bool(args.lock), "provide both wheelhouse and hash lock, or neither")
        source = args.source.resolve(strict=True)
        output = args.output_dir.resolve()
        require(not (args.rocm_host_compat and args.lds_dtype),
                "LDS builds already include the ROCm host compatibility guards")
        host_compat = bool(args.rocm_host_compat or args.lds_dtype)
        if host_compat:
            require(args.gpu_arch == "gfx1030" and args.commit.lower() == HOST_COMMIT,
                    "host compatibility requires exact reviewed gfx1030 host source")
            require(not output.exists() and not args.install,
                    "compatibility host requires a new output directory and separate installation")
        env = host_build_environment(clean_env())
        env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
                   GIT_TERMINAL_PROMPT="0", GIT_ALLOW_PROTOCOL="file")
        expected = args.commit.lower()
        require(git(["-C", str(source), "rev-parse", "refs/tags/v0.34.0^{commit}"], env) == expected,
                "local v0.34.0 tag does not match the supplied commit")
        with tempfile.TemporaryDirectory(prefix="alu-vllm-build-") as tmp:
            tmp = Path(tmp)
            checkout, built = tmp / "source", tmp / "wheels"
            built.mkdir()
            # Never reuse an existing working tree, untracked source or stale build output.
            git(["clone", "--no-local", "--no-checkout", "--", str(source), str(checkout)], env)
            git(["checkout", "--detach", expected], env, checkout)
            require(git(["rev-parse", "HEAD"], env, checkout) == expected, "checkout mismatch")
            require(not git(["status", "--porcelain", "--untracked-files=all"], env, checkout),
                    "fresh checkout not clean")
            require(not any(line.startswith("160000 ") for line in
                            git(["ls-files", "--stage"], env, checkout).splitlines()),
                    "source has submodules: provide a separately reviewed build recipe with pinned submodule sources")
            reviewed = expected == HOST_COMMIT and args.gpu_arch == "gfx1030"
            tree = git(["rev-parse", "HEAD^{tree}"], env, checkout)
            require(REVISION.fullmatch(tree) and (not reviewed or tree == HOST_TREE),
                    "host source tree mismatch")
            candidate = None
            lock_sha = None
            if host_compat:
                from rocm_host import apply, modules
                candidate = apply(checkout, expected, bool(args.lds_dtype))
                changed = git(["status", "--porcelain", "--untracked-files=all"], env, checkout)
                require({line.strip() for line in changed.splitlines()}
                        == {"M " + name for name in modules(bool(args.lds_dtype))},
                        "unexpected host source modifications")
            if args.lock:
                wheelhouse = args.wheelhouse.resolve(strict=True)
                require(wheelhouse.is_dir(), "wheelhouse must be local")
                lock = tmp / "requirements.lock"
                lock.write_text(validate_lock(args.lock.read_text(encoding="utf-8")))
                lock_sha = digest(lock)
                pip(["install", "--no-index", "--find-links", str(wheelhouse),
                     "--only-binary=:all:", "--require-hashes", "--no-cache-dir",
                     "-r", str(lock)], env)
            # The prepared stack must satisfy its own metadata. Never remove
            # torch's triton dependency or change RECORD to hide a conflict.
            env = host_build_environment(sdk_env())
            env.update(PYTORCH_ROCM_ARCH=args.gpu_arch, MAX_JOBS=str(args.max_jobs),
                       ROCPROFILER_QUEUE_INTERPOSITION="0", HSA_NO_SCRATCH_RECLAIM="1",
                       CARGO_NET_OFFLINE="true", HF_HUB_OFFLINE="1",
                       PIP_NO_INDEX="1")
            devel = Path(env["ROCM_HOME"])
            env.update(HIP_CLANG_PATH=str(devel / "lib/llvm/bin"),
                       HIP_DEVICE_LIB_PATH=str(devel.parent / "_rocm_sdk_core/lib/llvm/amdgcn/bitcode"))
            env["PATH"] = os.pathsep.join([str(devel / "bin"),
                str(devel / "lib/llvm/bin"), str(devel.parent / "_rocm_sdk_core/bin"), env["PATH"]])
            require((devel / "bin/hipcc").is_file(), "ROCm SDK compiler missing; initialize the SDK first")
            pip(["check"], env)
            run([sys.executable, "-I", "-c",
                 "import torch,triton; assert torch.version.hip, 'ROCm PyTorch required'; print(torch.__version__, triton.__version__)"], env)
            # setup.py needs the checkout on sys.path; invoke only the pinned
            # trusted source with sanitized environment and no pip build isolation.
            build_env = env
            version_policy = None
            if candidate is not None:
                build_env, version_policy = variant_build_environment(
                    env, expected, probe_variant_stack(env))
                candidate["version_policy"] = version_policy
            elif reviewed and lock_sha is not None:
                # Check the same ROCm stack for a release-bound stock build,
                # but never pass a version override to the stock subprocess.
                _, version_policy = variant_build_environment(
                    env, expected, probe_variant_stack(env))
                version_policy = dict(version_policy, method="upstream-scm-v1",
                                      expected_version="0.34.0+rocm100")
            run([sys.executable, "setup.py", "bdist_wheel", "-d", str(built)], build_env, checkout)
            wheels = list(built.glob("*.whl"))
            require(len(wheels) == 1, "expected exactly one fresh vLLM wheel")
            from packaging.utils import parse_wheel_filename
            from email.parser import BytesParser
            import zipfile
            name, version, _, tags = parse_wheel_filename(wheels[0].name)
            require(name == "vllm" and HOST_VERSION.fullmatch(str(version))
                    and any(t.interpreter == "cp312" and t.platform.endswith("x86_64") for t in tags),
                    "unexpected vLLM wheel name, version or platform")
            if version_policy is not None:
                require(str(version) == version_policy["expected_version"],
                        "host wheel version differs from exact reviewed build policy")
            with zipfile.ZipFile(wheels[0]) as archive:
                entries = [n for n in archive.namelist() if n.endswith(".dist-info/METADATA")]
                require(len(entries) == 1, "unexpected vLLM metadata inventory")
                info = BytesParser().parsebytes(archive.read(entries[0]))
                require(info["Name"].lower() == "vllm" and info["Version"] == str(version),
                        "vLLM metadata mismatch")
            if candidate:
                from rocm_host import verify_wheel
                checked = verify_wheel(wheels[0], bool(args.lds_dtype))
                candidate["host_version"] = checked["host_version"]
                require(checked["modules"] == candidate["modules"] and checked["variant"] == candidate["variant"]
                        and checked["host_commit"] == expected
                        and checked["host_version"] == version_policy["expected_version"],
                        "host wheel candidate source/version mismatch")
            elif reviewed:
                from rocm_host import verify_stock_preimages
                candidate = verify_stock_preimages(wheels[0])
                require(candidate["host_commit"] == expected
                        and candidate["host_version"] == str(version),
                        "stock host preimages or version differ")
                candidate["version_policy"] = version_policy or {
                    "method": "upstream-scm-v1", "expected_version": str(version),
                    "host_commit": expected, "target_device": "rocm", "stack": None}
            output.mkdir(parents=True, exist_ok=not host_compat)
            target = output / wheels[0].name
            report_path = None
            if candidate is not None:
                report_path = (output / ("vllm-lds-build.json" if args.lds_dtype
                                else "vllm-rocm-host-build.json")) if host_compat else target.with_suffix(".build.json")
                require(not report_path.exists(), "host build receipt already exists")
                candidate.update(schema=1, source_tree=tree, gpu_arch=args.gpu_arch,
                                 builder_sha256=digest(Path(__file__).resolve()),
                                 dependency_lock_sha256=lock_sha, wheel=target.name,
                                 wheel_sha256=digest(wheels[0]), requested_dtype=args.lds_dtype,
                                 available_dtypes=["float16", "bfloat16"] if args.lds_dtype else [],
                                 status="build-only; physical-qualification-required")
            # Exclusive creation; if a new receipt fails, remove only outputs
            # created by this invocation, never an older approved artifact.
            created_report = False
            with wheels[0].open("rb") as src, target.open("xb") as dst:
                try:
                    shutil.copyfileobj(src, dst)
                    dst.close()
                    if report_path is not None:
                        require(digest(target) == candidate["wheel_sha256"], "copied host wheel differs")
                        with report_path.open("x", encoding="utf-8") as stream:
                            created_report = True
                            json.dump(candidate, stream, indent=2, allow_nan=False)
                            stream.write("\n")
                except BaseException:
                    dst.close()
                    target.unlink()
                    if created_report:
                        report_path.unlink()
                    raise
            print(f"Built {target}\nSHA-256: {digest(target)}\nSource commit: {expected}", flush=True)
            if host_compat:
                print("Verified-source host variant; do not replace baseline.", flush=True)
            if args.install:
                pip(["install", "--no-index", "--no-deps", "--no-cache-dir", str(target)], env)
                pip(["check"], env)
                run([sys.executable, "-I", "-c", "import vllm,torch; assert torch.version.hip; print(vllm.__version__)"], env)
            print("Build complete; target runtime/GPU qualification remains required.")
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"Build refused or failed: {exc}", file=sys.stderr)
        print("Use a fresh environment after a failed package install. No metadata workaround is attempted.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
