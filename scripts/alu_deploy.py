# SPDX-License-Identifier: GPL-3.0-only
"""Local, explicit deployment for the unqualified ALU development source."""
import argparse
import hashlib
import json
import fcntl
from importlib import metadata
import ipaddress
import os
from pathlib import Path
import platform
import re
import shutil
import stat
import subprocess
import sys
import sysconfig
import tempfile

# -I/-P intentionally omit the script directory. Trust only this reviewed
# checkout's sibling modules; never depend on CWD, PYTHONPATH or a .pth shim.
sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
HOST_VERSION = re.compile(r"0\.34\.0(?:\+[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*)?")
SHA256 = re.compile(r"[0-9a-fA-F]{64}")
REVISION = re.compile(r"[0-9a-fA-F]{40}")
REMOTE_MODEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*")
MASKS = ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES",
         "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def require_isolated_runner(source=None):
    source = os.environ if source is None else source
    require(source.get("ALU_CI_ISOLATED_RUNNER") == "1",
            "qualification requires a reserved disposable GPU host/VM; "
            "set ALU_CI_ISOLATED_RUNNER=1 only after stopping other workloads")


def clean_env(source=None):
    """Do not inherit package-index, Python import or dynamic-loader injections."""
    source = os.environ if source is None else source
    prefixes = ("PYTHON", "LD_", "PIP_", "UV_", "DYLD_", "GIT_")
    env = {k: v for k, v in source.items() if not k.startswith(prefixes)
           and k not in ("BASH_ENV", "ENV", "VIRTUAL_ENV", "ROCP_TOOL_ATTACH")}
    env.pop("VLLM_API_KEY", None)
    env.update(PIP_CONFIG_FILE=os.devnull, PYTHONNOUSERSITE="1",
               PYTHONUNBUFFERED="1", VLLM_NO_USAGE_STATS="1",
               HF_HUB_DISABLE_TELEMETRY="1", DO_NOT_TRACK="1")
    return env


def check_target(*, require_host=True):
    require(sys.flags.isolated and not sys.flags.optimize, "invoke with the target venv's python -I (no -O)")
    require(os.geteuid() != 0, "do not install or serve as root")
    require(sys.prefix != sys.base_prefix, "a dedicated virtual environment is required")
    require(sys.version_info[:2] == (3, 12) and platform.system() == "Linux"
            and platform.machine() == "x86_64", "Linux x86_64 CPython 3.12 required")
    # A venv exposing system packages defeats the isolated installation contract.
    cfg = Path(sys.prefix) / "pyvenv.cfg"
    require(cfg.is_file() and re.search(
        r"(?im)^\s*include-system-site-packages\s*=\s*false\s*$",
        cfg.read_text()), "venv must not expose system site-packages")
    if require_host:
        require(HOST_VERSION.fullmatch(metadata.version("vllm")), "vLLM 0.34.0 required")


def sdk_env():
    env = clean_env()
    site = Path(sysconfig.get_path("purelib")).resolve()
    require(site.is_relative_to(Path(sys.prefix).resolve()), "site-packages outside target venv")
    devel, core = site / "_rocm_sdk_devel", site / "_rocm_sdk_core"
    require(devel.is_dir() and core.is_dir(),
            "matching TheRock SDK must be provisioned in the target venv "
            "(_rocm_sdk_devel and _rocm_sdk_core); use its python -I, not system Python")
    require(not env.get("ALU_W4A16_EXT"), "deployment requires the verified bundled W4A16 extension; unset ALU_W4A16_EXT")
    env.update(ROCM_HOME=str(devel), ROCM_PATH=str(devel), HIP_PATH=str(devel),
               LD_LIBRARY_PATH=":".join(str(p) for p in (
                   devel / "lib", devel / "lib/rocm_sysdeps/lib",
                   core / "lib", core / "lib/rocm_sysdeps/lib", site / "lib")),
               VLLM_TARGET_DEVICE="rocm")
    env["PATH"] = str(Path(sys.prefix) / "bin") + os.pathsep + env.get("PATH", os.defpath)
    return env


def run(args, env, cwd="/"):
    subprocess.run(args, env=env, cwd=cwd, check=True)


def pip(args, env):
    run([sys.executable, "-I", "-m", "pip", "--isolated",
         "--disable-pip-version-check", *args], env)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stage_wheel(path, expected, directory):
    require(SHA256.fullmatch(expected or ""), "a trusted SHA-256 digest is required")
    path = Path(path)
    require(path.suffix == ".whl" and path.is_file(), "explicit local wheel required")
    target = Path(directory) / path.name
    with path.open("rb") as source, target.open("xb") as dest:
        shutil.copyfileobj(source, dest)
    require(digest(target) == expected.lower(), f"SHA-256 mismatch for {path.name}")
    return target


def installed(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def source_versions():
    sys.path.insert(0, str(ROOT))
    from alu_wheel_contract import version_at
    return (version_at(ROOT / "wheel/alu_attn"),
            version_at(ROOT / "addons/alu_qwen3827"))


# Run in a fresh isolated interpreter with the loader path set BEFORE startup.
# Check the actual native ABI, not merely the existence of files or the report.
PROBE = """import json, sys
sys.path.insert(0, sys.argv[1])
from alu_build_manifest import native_identity
from alu_native_contract import verify_installed_native
from pathlib import Path
root = Path(sys.argv[1])
result = verify_installed_native(native_identity(root), tp=int(sys.argv[2]),
                                 expected_hashes=json.loads(sys.argv[3]))
print('Native identity, RECORD and ABI checks passed for', len(result), 'extensions.')
"""

def verify_installed(env, tp=0, *, expected_hashes=None):
    engine, addon = source_versions()
    require(installed("alu-attn") == engine, f"expected development engine {engine}")
    actual_addon = installed("alu-qwen3827")
    require(actual_addon in (None, addon), f"expected matching add-on {addon} or no add-on")
    pip(["check"], env)
    args = [sys.executable, "-I", str(ROOT / "scripts/check_installed_plugins.py")]
    if actual_addon is None:
        args.append("--engine-only")
    run(args, env)
    run([sys.executable, "-I", "-c", PROBE, str(ROOT), str(tp), json.dumps(expected_hashes)], env)
    run([sys.executable, "-I", "-c", "import vllm; from vllm.entrypoints.cli.main import main; assert callable(main)"], env)


def install(args):
    check_target()
    require(installed("alu-attn") is None and installed("alu-qwen3827") is None,
            "target already contains ALU; use a fresh venv, never force-reinstall")
    require(bool(args.addon) == bool(args.addon_sha256),
            "provide both add-on path and digest, or neither")
    env = sdk_env()
    pip(["check"], env)
    run([sys.executable, "-I", "-c", "import torch; assert torch.version.hip, \"ROCm-enabled PyTorch required\""], env)
    sys.path.insert(0, str(ROOT))
    from alu_wheel_contract import verify_wheel
    from alu_native_contract import verify_native_archive
    with tempfile.TemporaryDirectory(prefix="alu-install-") as temporary:
        wheels = [stage_wheel(args.engine, args.engine_sha256, temporary)]
        verify_wheel(wheels[0], ROOT, "engine")
        native = verify_native_archive(wheels[0])
        expected_hashes = {name: item["sha256"] for name, item in native.items()}
        if args.addon:
            wheels.append(stage_wheel(args.addon, args.addon_sha256, temporary))
            verify_wheel(wheels[1], ROOT, "addon")
        # No indexes, dependency resolution, downloads, source builds or implicit upgrades.
        pip(["install", "--no-index", "--no-deps", "--no-cache-dir",
             "--only-binary=:all:", *map(str, wheels)], env)
    verify_installed(env, expected_hashes=expected_hashes)
    print("Install verified. Full ROCm execution remains unqualified.")


def read_key(path):
    # Reject symlinks, other owners and group/world access. Open before checking
    # metadata so the checked inode is the inode we actually read.
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid()
                and not info.st_mode & 0o077, "API key file must be owner-only and regular")
        raw = stream.read(4097)
    require(len(raw) <= 4096, "API key file too large")
    key = raw.decode("ascii").rstrip("\r\n")
    require(32 <= len(key) <= 512 and all(33 <= ord(c) <= 126 for c in key),
            "API key must be 32-512 printable non-whitespace ASCII characters")
    return key


def network_policy(host, allow_network, key):
    address = ipaddress.ip_address(host)
    require(address.is_loopback or (allow_network and key),
            "non-loopback binding requires --allow-network and --api-key-file")
    return str(address)


def apply_gpu_mask(env, requested, tp):
    if requested is None:
        return
    devices = requested.split(",")
    require(all(re.fullmatch(r"0|[1-9][0-9]*", d) for d in devices)
            and len(devices) == len(set(devices)) and len(devices) >= tp,
            "GPU list must contain distinct nonnegative ordinals and cover TP")
    # Never silently broaden inherited device isolation. Other mask types use
    # different ordinal namespaces; leave them alone or ask for a clean shell.
    require(not any(name in env for name in MASKS[1:]),
            "explicit --gpus conflicts with inherited HIP/CUDA/ordinal mask")
    require("ROCR_VISIBLE_DEVICES" not in env or env["ROCR_VISIBLE_DEVICES"] == requested,
            "explicit --gpus conflicts with inherited ROCR_VISIBLE_DEVICES")
    env["ROCR_VISIBLE_DEVICES"] = requested


def model_args(args, env):
    local = Path(args.model).expanduser()
    if local.is_dir():
        local = local.resolve()
        require((local / "config.json").is_file(), "local model config.json is missing")
        require(not args.allow_download and not args.revision,
                "download/revision flags apply only to remote model IDs")
        result = [str(local)]
        if args.trust_local_code:
            result.append("--trust-remote-code")
        template = local / "chat_template.jinja"
        if template.is_file():
            result.extend(["--chat-template", str(template)])
    else:
        require(args.allow_download and REMOTE_MODEL.fullmatch(args.model)
                and REVISION.fullmatch(args.revision or ""),
                "remote model needs --allow-download and an immutable 40-hex --revision")
        require(not args.trust_local_code, "remote code execution requires a reviewed local snapshot")
        result = [args.model, "--revision", args.revision]
    if args.allow_download:
        env.update(HF_HUB_OFFLINE="0", TRANSFORMERS_OFFLINE="0")
    else:
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    return result


def serve_command(args, env):
    tuned = args.profile == "tuned"
    bf16 = args.dtype == "bfloat16"
    require(not (args.rocm_host_compat and args.lds_dtype),
            "LDS host already includes ROCm compatibility guards")
    if args.rocm_host_compat:
        require(not tuned and not args.reuse_cache and not args.allow_download
                and not args.trust_local_code and env.get("ALU_CI_ISOLATED_RUNNER") == "1"
                and ipaddress.ip_address(args.host).is_loopback,
                "host compatibility requires isolated local qualification")
    # LDS selection must be explicit; never inherit a different precision.
    env.pop("ALU_LDS_DTYPE", None)
    if args.lds_dtype:
        require(args.lds_dtype == args.dtype,
                "LDS option must match --dtype; neither option casts tensors")
        require(not tuned and not args.int4 and not args.reuse_cache
                and not args.trust_local_code and not args.allow_download
                and env.get("ALU_CI_ISOLATED_RUNNER") == "1"
                and ipaddress.ip_address(args.host).is_loopback,
                "LDS compatibility requires isolated local unquantized qualification and fresh caches")
        require(env.get("ALU_DISABLE", "").strip().lower() in ("", "0", "false", "no", "off"),
                "LDS compatibility cannot override ALU_DISABLE")
        if env.get("VLLM_BATCH_INVARIANT", "0") not in ("", "0"):
            require(env["VLLM_BATCH_INVARIANT"] == "1" and args.lds_dtype == "float16"
                    and args.graphs is not True,
                    "invariant LDS requires explicit eager FP16 qualification")
        env["ALU_LDS_DTYPE"] = args.lds_dtype
        # This option deliberately selects the host unified-attention path;
        # native ALU attention is not reconfigured by a host tile setting.
        env["ALU_DISABLE_BACKEND"] = "1"
        env["ALU_DISABLE_TRITON_PIN"] = "1"
        env["VLLM_TRITON_FORCE_FIRST_CONFIG"] = "0"
    if bf16:
        require(not tuned and not args.int4, "BF16 is a host qualification-only unquantized profile")
        require(not args.trust_local_code and not args.allow_download,
                "BF16 qualification requires a reviewed local snapshot without remote code")
        # No native BF16 route and no host tuning override. These are
        # explicit diagnostic settings, not new FP16 production defaults.
        env["ALU_ALLOW_BF16_FP16_ATTENTION"] = "0"
        env["ALU_DISABLE_TRITON_PIN"] = "1"
        env["VLLM_TRITON_FORCE_FIRST_CONFIG"] = "0"
    if args.served_name is None:
        args.served_name = "qwen3.8-27b-gptq-4bit" if args.int4 else "qwen3.8-27b"
    gmu = args.gmu if args.gmu is not None else (0.92 if tuned else 0.85)
    max_len = args.max_len if args.max_len is not None else (262144 if tuned else 8192)
    graphs = args.graphs if args.graphs is not None else tuned
    # Never let experimental peer-link diagnostics escape the isolated,
    # local managed qualification profile. Explicit opt-in remains possible.
    if any(env.get(k, "").strip().lower() not in ("", "0", "false", "no", "off")
           for k in ("ALU_QR_ALLOW_PCIE", "ALU_QR_QUALIFICATION_EVIDENCE")):
        require(not tuned and not bf16 and args.tp in (2, 4)
                and not args.reuse_cache and not args.allow_download and not args.trust_local_code
                and not args.allow_network and ipaddress.ip_address(args.host).is_loopback
                and env.get("ALU_CI_ISOLATED_RUNNER") == "1",
                "experimental QR requires isolated local FP16 TP2/TP4 qualification")
    # Preserve original tuning defaults without overriding operator choices.
    if tuned:
        for name, value in {
            "PYTORCH_ROCM_ARCH": "gfx1030",
            "HIP_FORCE_DEV_KERNARG": "1",
            "NCCL_P2P_DISABLE": "0",
            "VLLM_SKIP_P2P_CHECK": "0",
            "TORCH_BLAS_PREFER_HIPBLASLT": "0",
            "PYTORCH_TUNABLEOP_ENABLED": "0",
            "PYTORCH_TUNABLEOP_TUNING": "0",
            "PYTORCH_TUNABLEOP_RECORD_UNTUNED": "0",
            "PYTORCH_TUNABLEOP_EXPLICIT_LOAD": "0",
            "VLLM_USE_NCCL_SYMM_MEM": "0",
            "VLLM_USE_DEEP_GEMM": "0",
            "VLLM_USE_FLASHINFER_SAMPLER": "0",
            "OMP_NUM_THREADS": "8",
            "TOKENIZERS_PARALLELISM": "false",
            "TORCHINDUCTOR_BUNDLE_TRITON_INTO_FX_GRAPH_CACHE": "0",
        }.items():
            env.setdefault(name, value)
    require(args.served_name and not args.served_name.startswith("-"), "invalid served model name")
    require(1 <= args.port <= 65535, "port must be in 1..65535")
    require(1 <= args.tp <= 256, "TP must be in 1..256")
    require(0 < gmu <= 1, "GPU utilization must be in (0,1]")
    require(0 < max_len and 0 < args.max_seqs and 0 < args.mbt,
            "model length, sequences and batched tokens must be positive")
    # Do not accept an inherited key as an implicit network opt-in.
    env.pop("VLLM_API_KEY", None)
    env.update(VLLM_SERVER_DEV_MODE="0", VLLM_ALLOW_INSECURE_SERIALIZATION="0")
    key = read_key(args.api_key_file) if args.api_key_file else None
    host = network_policy(args.host, args.allow_network, key)
    if key:
        env["VLLM_API_KEY"] = key  # do not put the key on argv or print env
    apply_gpu_mask(env, args.gpus, args.tp)
    model = model_args(args, env)
    argv = [str(Path(sys.prefix) / "bin/vllm"), "serve", *model,
            "--load-format", "safetensors",
            "--served-model-name", args.served_name,
            "--dtype", args.dtype, "--kv-cache-dtype", "auto" if bf16 else "float16",
            "--tensor-parallel-size", str(args.tp),
            "--gpu-memory-utilization", str(gmu),
            "--max-model-len", str(max_len),
            "--max-num-seqs", str(args.max_seqs),
            "--max-num-batched-tokens", str(args.mbt),
            "--host", host, "--port", str(args.port)]
    if args.lds_dtype:
        argv.extend(["--attention-backend", "TRITON_ATTN"])
    if args.int4:
        argv.extend(["--quantization", "gptq"])
    if not graphs:
        argv.append("--enforce-eager")
    # C16-F05: keep graph capture enabled, but explicitly disable the
    # host custom collective in every managed graph launch (all profiles).
    # Eager uses the host's default enable request, subject to ALU's
    # config/worker safety gate. Respect explicit operator disable controls.
    if args.lds_dtype or bf16 or graphs or any(env.get(name, "").strip().lower() not in ("", "0", "false", "no", "off")
                     for name in ("ALU_DISABLE_CUSTOM_AR", "ALU_PLATFORM_COMPAT_ONLY", "VLLM_BATCH_INVARIANT")):
        argv.append("--disable-custom-all-reduce")
    # Qwen launchers explicitly opt into text-only operation in both profiles.
    # Keep generic qualification usable for other models without forcing it.
    if tuned or args.language_model_only:
        argv.append("--language-model-only")
    if tuned or args.skip_mm_profiling:
        argv.append("--skip-mm-profiling")
    if tuned:
        argv.extend(["--block-size", "1024", "--enable-prefix-caching",
                     "--mamba-cache-mode", "align", "--prefix-match-unit", "64",
                     "--prefix-cache-retention-interval", "1024",
                     "--enable-mamba-shared-prefix-checkpoint",
                     "--enable-chunked-prefill", "--generation-config", "auto",
                     "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder",
                     "--reasoning-parser", "qwen3",
                     "--default-chat-template-kwargs", '{"preserve_thinking":true}',
                     "--enable-per-request-metrics", "--enable-force-include-usage",
                     "--enable-prompt-tokens-details"])
        if graphs:
            argv.extend(["--compilation-config",
                         '{"mode":3,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,3,4,5,6,7,8,9]}'])
    return argv


def private_cache(env, parent, argv=None):
    parent = Path(parent).expanduser().absolute()
    parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    def check_dir(path):
        info = path.lstat()
        require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid()
                and not info.st_mode & 0o077, "cache directory must be private and owner-controlled")
    check_dir(parent)
    require(parent.resolve() == parent, "cache root must not traverse symlinks")
    if argv is None:
        cache = Path(tempfile.mkdtemp(prefix="alu-run-", dir=parent))
    else:
        # Include installed stack RECORDs and compiler-relevant options.
        stack = {"system": list(platform.uname())}
        for name in ("alu-attn", "alu-qwen3827", "vllm", "torch", "triton", "rocm"):
            try:
                dist = metadata.distribution(name)
                stack[name] = [dist.version, hashlib.sha256(
                    (dist.read_text("RECORD") or "").encode()).hexdigest()]
            except metadata.PackageNotFoundError:
                stack[name] = None
        relevant = {k: v for k, v in env.items() if k in MASKS
                    or k.startswith(("ALU_", "HSA_OVERRIDE_GFX_VERSION", "PYTORCH_", "TORCHINDUCTOR_", "TRITON_"))
                    or k in ("HIP_FORCE_DEV_KERNARG", "VLLM_TARGET_DEVICE", "VLLM_TRITON_FORCE_FIRST_CONFIG",
                             "VLLM_ROCM_USE_AITER", "VLLM_USE_NCCL_SYMM_MEM", "NCCL_P2P_DISABLE")}
        model_config = Path(argv[2]) / "config.json"
        config_hash = digest(model_config) if model_config.is_file() else None
        key = hashlib.sha256(json.dumps([sys.prefix, stack, argv, relevant, config_hash],
                                       sort_keys=True).encode()).hexdigest()
        cache = parent / ("alu-" + key)
        cache.mkdir(mode=0o700, exist_ok=True)
        check_dir(cache)
        fd = os.open(cache / ".lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException:
            os.close(fd)
            raise RuntimeError("cache in use; omit --reuse-cache for isolated storage")
        os.set_inheritable(fd, True)  # keep lock across foreground exec
    for variable, name in (("TORCHINDUCTOR_CACHE_DIR", "inductor"),
                           ("TRITON_CACHE_DIR", "triton"),
                           ("VLLM_CACHE_ROOT", "vllm")):
        child = cache / name
        child.mkdir(mode=0o700, exist_ok=True)
        check_dir(child)
        env[variable] = str(child)
    return cache


def serve(args):
    check_target()
    env = sdk_env()
    argv = serve_command(args, env)
    if args.lds_dtype or args.rocm_host_compat:
        from rocm_host import verify_installed as verify_host
        verify_host(bool(args.lds_dtype))
    # Preflight sees the exact same GPU visibility, HSA overrides and SDK as launch.
    probe_env = {k: v for k, v in env.items() if k != "VLLM_API_KEY"}
    verify_installed(probe_env, tp=args.tp)
    if args.lds_dtype or args.rocm_host_compat:
        # Verify actual imports in the SDK-prepared worker, never the controller.
        args_verify = [sys.executable, "-I", str(ROOT / "scripts/verify_lds_install.py")]
        if args.rocm_host_compat:
            args_verify.append("--rocm-host-compat")
        run(args_verify, probe_env)
    if "VLLM_API_KEY" in env:
        # Test host support without sending the real credential to a probe.
        auth_env = dict(probe_env, VLLM_API_KEY="alu-auth-preflight-placeholder")
        run([sys.executable, "-I", "-c", "from vllm import envs; assert envs.VLLM_API_KEY == 'alu-auth-preflight-placeholder', 'host API key environment unsupported'"], auth_env)
    require(Path(argv[0]).is_file() and os.access(argv[0], os.X_OK), "vllm entry point missing")
    if args.check_only:
        print("Preflight passed; no server launched. GPU correctness and performance are not certified.")
        return
    cache = private_cache(env, args.cache_root, argv if args.reuse_cache else None)
    print(f"Private compiler caches: {cache}", flush=True)
    print(f"Starting {args.profile} foreground server on {args.host}:{args.port}; readiness is not implied.",
          flush=True)
    if not ipaddress.ip_address(args.host).is_loopback:
        print("WARNING: vLLM API keys protect only some routes. Restrict this listener and worker ports to trusted networks; use a TLS/authenticating reverse proxy.", file=sys.stderr, flush=True)
    os.chdir("/")
    # Execute the installed console script, retaining normal multiprocessing semantics.
    os.execve(sys.executable, [sys.executable, "-I", "-u", *argv], env)


def parser():
    top = argparse.ArgumentParser(description=__doc__)
    sub = top.add_subparsers(dest="action", required=True)
    ins = sub.add_parser("install", help="install verified local development wheels")
    ins.add_argument("--engine", required=True)
    ins.add_argument("--engine-sha256", required=True)
    ins.add_argument("--addon")
    ins.add_argument("--addon-sha256")
    ins.set_defaults(handler=install)
    srv = sub.add_parser("serve", help="run a foreground server without installing anything")
    srv.add_argument("--model", required=True)
    srv.add_argument("--allow-download", action="store_true")
    srv.add_argument("--revision")
    srv.add_argument("--trust-local-code", action="store_true",
                     help="execute reviewed local model code; never for remote IDs")
    srv.add_argument("--int4", action="store_true")
    from lds_host import add_lds_options
    add_lds_options(srv)
    srv.add_argument("--rocm-host-compat", action="store_true",
                     help="verify the guard-only host variant; no ALU acceleration requested")
    srv.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16",
                     help="BF16 is a host-only qualification diagnostic, not a tuned profile")
    srv.add_argument("--language-model-only", action="store_true",
                     help="serve text only, including VLM-wrapped checkpoints")
    srv.add_argument("--skip-mm-profiling", action="store_true",
                     help="skip multimodal profiling for the selected host configuration")
    srv.add_argument("--tp", type=int, default=4)
    srv.add_argument("--gpus")
    srv.add_argument("--host", default="127.0.0.1")
    srv.add_argument("--port", type=int, default=8000)
    srv.add_argument("--allow-network", action="store_true",
                     help="trusted network only; API key is not a complete access-control boundary")
    srv.add_argument("--api-key-file", type=Path)
    srv.add_argument("--gmu", type=float)
    srv.add_argument("--max-len", type=int)
    srv.add_argument("--max-seqs", type=int, default=3)
    srv.add_argument("--mbt", type=int, default=8192)
    srv.add_argument("--served-name")
    srv.add_argument("--graphs", action=argparse.BooleanOptionalAction, default=None)
    srv.add_argument("--profile", choices=("qualification", "tuned"), default="qualification")
    srv.add_argument("--reuse-cache", action="store_true", help="reuse a private fingerprinted cache after qualification")
    srv.add_argument("--check-only", action="store_true", help="verify installed stack and configuration without starting server")
    srv.add_argument("--cache-root", default=str(Path.home() / ".cache/alu/serve"))
    srv.set_defaults(handler=serve)
    return top


def main():
    os.umask(0o077)
    args = parser().parse_args()
    try:
        args.handler(args)
    except (ValueError, OSError, RuntimeError, metadata.PackageNotFoundError,
            subprocess.CalledProcessError) as exc:
        print(f"Deployment refused or failed: {exc}", file=sys.stderr)
        if args.action == "install":
            print("Do not serve from a partially installed environment; recreate it if changed.",
                  file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
