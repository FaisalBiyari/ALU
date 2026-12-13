# Deployment (development)

Target: ALU 0.14.0a1 / add-on 0.10.0a1, vLLM 0.34.0, Linux x86_64, Python 3.12, matching ROCm/TheRock SDK. An earlier source revision has reported native-build and installed ABI qualification on one gfx1030 stack (see [BUILD.md](BUILD.md#qualification-record-2026-12-05)); current ABI 4 and full release qualification remain pending. Earlier published release assets are unchanged.

## Host and installation

Use a dedicated non-root virtual environment. Provision Python, pip, packaging, ROCm SDK, ROCm PyTorch, compatible Triton, AMD SMI, Rust and build tools from reviewed sources. Initialize the SDK separately. The historical build recipe used TheRock 10.0.0, torch 2.13.0+rocm10.0.0 and Triton 669b31ac; these are historical inputs, not a verified transitive lock.

```bash
export VENV=/path/to/dedicated-venv
# Independently approve the source and verify this reviewed v0.34.0 commit.
export VLLM_COMMIT=62d4bc3c7e33b1b6c906e233e6af2d3506c482ca
bash scripts/vLLM-0.34.0-Build.sh \
  --source /path/to/trusted/vllm-git --commit "$VLLM_COMMIT" \
  --wheelhouse /path/to/verified-wheelhouse \
  --lock /path/to/reviewed-requirements.lock \
  --output-dir dist/host --install
```

The host builder checks the exact local tag/commit, creates a fresh detached checkout and builds exactly one new wheel. The optional reviewed lock requires exact package pins and SHA-256 hashes for the dependency closure, without URLs, indexes or nested requirements. Both lock and local wheelhouse may be omitted in an already provisioned venv; existing packages are the operator's responsibility. Pip may consider existing packages satisfied without hashing them again. No automatic bootstrap, unpinned checkout, nightly index scraping, or torch METADATA/RECORD editing. A metadata conflict fails. Submodules require a separately reviewed pinned recipe; Cargo needs an offline cache. Upstream build tools can access the network; restrict the build environment itself if network isolation is required. C16.13 rejects inherited version/SCM, precompiled, and unreviewed CMake/FetchContent source overrides at the host-builder boundary. Patched host variants require the exact reviewed ROCm stack and a builder-generated, subprocess-only version override recorded in the receipt; stock retains the upstream version path. See [BUILD.md](BUILD.md#correction-1613-exact-host-variant-version-f-15). The reviewed commit is recorded above; no fully approved transitive production dependency lock is supplied yet.

Follow [BUILD.md](BUILD.md) to build the two development wheels. Obtain expected digests from the trusted build/manifest, not from an untrusted copy alone.

```bash
bash scripts/ALU-v0.14.0a1-Install.sh \
  --engine dist/source-build/alu_attn-0.14.0a1-cp312-cp312-linux_x86_64.whl \
  --engine-sha256 "$ENGINE_SHA256" \
  --addon dist/source-build/alu_qwen3827-0.10.0a1-py3-none-any.whl \
  --addon-sha256 "$ADDON_SHA256"
```

Omit both add-on arguments for engine-only. Installer requires a fresh venv without ALU, verifies the copied wheel digest and source wheel contract before offline local installation, then checks dependencies, plugin discovery, host import and native ABI markers. Recreate the venv after a failed install; never serve from a partially installed environment. The checks do not qualify GPU execution.

## Qualification first, tuned serving afterward

Both profiles have identical security policies. The C16-F05 containment disables the host custom all-reduce with graphs in either profile, keeping graph capture and other optimizations enabled. In eager mode the host's normal enable request is preserved subject to the platform and unanimous TP startup gate; explicit disable settings win. This does not disable independent ALU QuickReduce. The versioned FP16/INT4 launchers default to the original tuned settings; select --profile qualification for initial testing. The generic Python launcher defaults to qualification.

| Setting | Qualification | Tuned |
| --- | --- | --- |
| TP | 4 | 4 |
| GPU utilization | 0.85 | 0.92 |
| Context | 8192 | 262144 |
| Max sequences / batched tokens | 3 / 8192 | 3 / 8192 |
| Precision | FP16 / FP16 KV | FP16 / FP16 KV |
| Graphs | eager | FULL_DECODE_ONLY, mode 3, capture sizes 1 through 9 |
| Block size | host default | 1024 |
| Prefix and Mamba checkpoint caching | host defaults | original align mode, match unit 64, retention 1024 |
| Chunked prefill | host defaults | enabled |
| Host custom all-reduce | candidate in explicit eager mode | disabled with graphs; candidate in explicit eager mode |
| Tool/reasoning parsers | host defaults | qwen3_coder / qwen3 |

Both versioned Qwen FP16 and INT4 launchers include `--language-model-only` and `--skip-mm-profiling` in either profile, preventing unnecessary multimodal encoder profiling for VLM-wrapped text checkpoints. The generic Python qualification command accepts these two explicit flags without enabling them for unrelated models. The tuned profile retains those flags, generation config, preserve-thinking, request metrics, usage details and ROCm tuning defaults. INT4 uses GPTQ. Existing VENV, MODEL, TP, GU, PORT, GMU, MAX_LEN, MAX_SEQS, MBT and SMN overrides work; explicit CLI options override them. HSA override and ALU force/disable policies are preserved; set HSA_OVERRIDE_GFX_VERSION=10.3.0 explicitly on operator-qualified compatible cards. GPU masks are inherited unless explicitly selected; conflicting masks are rejected.

```bash
export MODEL=/path/to/local/Qwen3.8-27B
export TP=4 GU=0,1,2,3
bash scripts/vLLM-0.34.0-ALU-v0.14.0a1-Qwen3.8-27B-fp16-serve.sh --profile qualification --check-only
bash scripts/vLLM-0.34.0-ALU-v0.14.0a1-Qwen3.8-27B-fp16-serve.sh --profile qualification
```

Check health, actual inference, correctness, memory, routing and graph replay. Stop the qualification server. Check and run the tuned profile:

```bash
bash scripts/vLLM-0.34.0-ALU-v0.14.0a1-Qwen3.8-27B-fp16-serve.sh --check-only
bash scripts/vLLM-0.34.0-ALU-v0.14.0a1-Qwen3.8-27B-fp16-serve.sh --reuse-cache
```

For GPTQ use the INT4 launcher and the actual local GPTQ SafeTensors checkpoint. Both support --no-graphs, --graphs, --max-len, --gmu, --check-only and other documented CLI options. Check-only performs import and configuration preflight, not GPU correctness or a server readiness check. QuickReduce graph opt-in is not automatic: see [CONCURRENCY.md](CONCURRENCY.md). Matching historical throughput after kernel changes must be measured.

## Security and lifecycle

- Loopback is the default in both profiles. Non-loopback IP binding requires explicit --allow-network and --api-key-file. Prefer loopback behind an authenticating TLS reverse proxy; vLLM's key does not protect every route. Restrict worker and HTTP ports, and verify authentication before exposing the listener.
- Supply a strong key in an owner-only regular file outside the checkout. It is passed via the host API key environment, not argv or logs. A non-secret placeholder checks host environment support; actual middleware behavior requires runtime testing.
- SafeTensors loading is required. Remote model downloads need --allow-download and a full immutable --revision. Remote code is not enabled automatically; --trust-local-code is limited to an explicitly reviewed local snapshot including its dependencies. Offline flags are not an OS sandbox.
- Serving never installs packages. Managed deployment refuses external W4A16 extension paths to enforce the verified bundled ABI. Local sources and environment must be trusted.
- Private per-run compiler caches are the default. After qualification, --reuse-cache uses an owner-only fingerprinted cache with an exclusive process lock. The fingerprint includes installed distribution RECORDs, host, model config/revision and selected runtime options. Use immutable model/stack inputs and fresh caches after other dependency or driver changes. No historical alu0914 caches are used.
- Foreground serving preserves exit status. Manage the complete worker process group, logs, readiness, timeouts and restarts with a supervisor; there are no stale PID files, automatic daemonization or unrelated process kills.

The original 0.13.3 scripts and host bootstrap are preserved under scripts/deprecated. The active old release filenames refuse execution instead of silently mixing development and released wheels. Published historical assets are unchanged and are not covered by the hardened launcher.

## Troubleshooting and rollback

| Symptom | Safe response |
| --- | --- |
| Host wheel version or source preimage mismatch | Stop. Rebuild from the exact reviewed local tag and stack. Do not relabel a wheel, edit installed METADATA/RECORD, or set an inherited SCM override. |
| Native import, ABI or RECORD check fails | Discard the incomplete venv; verify source and wheel hashes, then build/install the matching pair in a fresh venv. Do not copy individual shared libraries between builds. |
| ALU does not activate | Check fresh-process GPU visibility, ROCm torch, actual ISA and component diagnostics. Use HSA override/force only for operator-qualified compatible hardware. Disable wins. |
| Host warmup or attention fails | Capture the exact private log and review the stock/guard/LDS distinction. Guard and LDS are separate qualification-only host builds, not automatic fixes. |
| QuickReduce unavailable | Use the ordinary host collective path, review rank/topology/ABI evidence and keep experimental PCIe disabled. Do not force a route or bypass collective consensus. |
| Wrong tokens, nonfinite values or numerical gate failure | Stop using that candidate for serving; retain exact inputs, route and sealed evidence. Do not relax acceptance limits or compare after histories diverge. |
| OOM, startup/cleanup failure or leftover GPU clients | Stop the owned server process group using the supervisor; check the reserved environment is idle before any restart. Do not kill unrelated GPU clients or reset a shared GPU. |
| Listener or authentication failure | Keep the service loopback-only or stopped; verify the security policy and actual middleware before any network exposure. |

Rollback is a deployment decision, not an in-place downgrade. Retain the
previous independently approved source, wheel hashes, dependency lock, model
snapshot, configuration and separate venv. Stop the candidate and its owned
workers, verify ports and GPU clients have drained, then start the known-good
environment with its own reviewed configuration and caches. Never mix ABI 4
and historical libraries, reuse unqualified artifacts, or claim that a
previous historical release is safe solely because rollback succeeded.
Check authentication, actual inference and the relevant numerical/route scope
after rollback. If no qualified prior deployment exists, leave ALU disabled or
the service stopped until a safe host path is established.

## Validation

Run python -m unittest discover -s tests -p 'test_deployment.py' -v. CPU checks exercise both profiles, original tuning arguments, shell quoting, security decisions, checksums, masks, lock parsing, cache isolation and check-only behavior. Actual dependency provisioning, native builds, vLLM startup/authentication and FP16/GPTQ GPU performance remain qualification gates.

## BF16 diagnostic profile (C16.5)

Use the generic managed launcher with --profile qualification --dtype
bfloat16, a reviewed local unquantized snapshot and explicit TP. It requests
bfloat16 model dtype, cache dtype auto, disables the host custom collective,
ALU's Triton first-config tuning and BF16 narrowing. Eager/graph selection
is explicit; neither is guaranteed to work on gfx1030. Tuned and GPTQ BF16
are rejected. This is an isolated host compatibility diagnostic, not a
supported production BF16 acceleration claim. Verify actual worker dtypes
and route evidence. All FP16/INT4 defaults, security and tuned args remain
unchanged. See GPU_QUALIFICATION.md for F06 reproduction.

## LDS compatibility options (Correction 16.5.1)

FP16 remains the default production dtype on gfx1030. The separate LDS
host wheel supports --lds-fp16 with --dtype float16 and --lds-bf16 with
--dtype bfloat16. These are mutually exclusive, local qualification-only
options; see BUILD.md and GPU_QUALIFICATION.md. Both explicitly select
host TRITON_ATTN rather than native ALU attention, cap eligible KV tiles
at 16, and use one pipeline stage. Neither changes dtype. C16.8 explicitly
disables the native attention backend, host Triton first-config tuning
and host custom all-reduce for either LDS flag, including eager mode.
QuickReduce's own existing qualification and consensus gates are unchanged.
Without either option, existing tuned and qualification command defaults
remain unchanged; generic native D256 uses the revised smaller query tile.
Use the freshly built `c16.9-lds-v4` host wheel (BUILD.md).


## Correction 16.7: isolated deployment entry point

Invoke the managed launcher using the prepared venv's python -I, or the
existing versioned wrapper. The script resolves its own reviewed sibling
modules even when Python safe-path mode omits the script directory and the
current directory is unrelated. No PYTHONPATH or import shim is necessary.
CPU regression exercises actual --help subprocesses from a foreign CWD.
Physical --check-only and clean installation remain required qualification
checks. The existing FP16 tuned/qualification serving arguments, LDS flag
names and security boundaries are unchanged.


## Correction 16.9: host fallback

The guard-only compatibility build is selected explicitly for
qualification with `--rocm-host-compat`. This verifies the installed
guard-only host in an isolated SDK-prepared process; it does not
activate ALU, change the chosen attention backend, disable JIT globally
or change dtype. Master disable still wins over every ALU force flag.
Use the standard unmodified host separately for stock reference.
The same host guards are included in the new LDS build.

The existing `--lds-fp16` flag may now be combined with
`VLLM_BATCH_INVARIANT=1` in isolated local unquantized eager
qualification. It requests fixed invariant host tiles, not native
ALU acceleration. The initial attention scope is D128; the host
still owns invariance and uses the 2D path. BF16, graphs and tuned
invariant LDS combinations are refused. This is not a production
invariance guarantee. Existing non-invariant FP16 defaults are unchanged.

For the reviewed gfx1030 host, retain the new stock/guard/LDS build receipts. Signed release qualification requires the canonical approved dependency lock and verified stack; ordinary no-lock diagnostics are not a release-qualified build.
