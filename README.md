# ALU Platform

**High-performance inference kernels for vLLM on AMD RDNA2 (gfx1030) GPUs.**

pip-installable vLLM plugins. They replace stock attention, GEMM, GDN (linear
attention), norm/activation, and all-reduce paths with gfx1030 HIP kernels.

- Runs on **unmodified, stock vLLM**. No fork, no source edits, no monkey-patching.
- Uses only vLLM's official out-of-tree extension points.
- On gfx1030 the ALU path is **on by default**.
- Every component can be disabled or forced via environment variables.
- One boot log line per component says what is active and why.

## Packages

| Package | Scope |
|---|---|
| `alu-attn` (this repository) | Base plugin, model-agnostic: ALU attention backend, GEMM kernel family, GDN decode/prefill kernels, fused RMSNorm, SwiGLU activation, QuickReduce + custom all-reduce. Works with any model vLLM supports. |
| `alu-qwen3827` (optional, distributed alongside) | Add-on for Qwen3.8-27B-class models: shape-tuned GDN decode kernel, GEMM dispatch, optimized model class registration. |

Priority:

- The wheel beats in-tree components (an activated out-of-tree platform is chosen before any builtin; `register_model` overrides explicitly).
- Where both cover a path, the general wheel beats the add-on.

## Requirements

- AMD RDNA2 GPU (**gfx1030**). Validated on 4× Radeon Pro W6800X / W6900X-class nodes, TP 1/2/4/8.
- Linux + ROCm (torch with ROCm support).
- **Python 3.12** (the current wheels are cp312, matching the ROCm prebuilt-wheel target).
- **vLLM 0.30.0 / 0.31.0 / 0.32.0 / 0.34.0** (ROCm builds):
  - The ALU engine `_C` is ABI-stable across these releases.
  - The QuickReduce `.so` is mapped per vLLM ABI: `0.34 → qr_gfx1030_vllm034.so` (shipped in the 0.9.14 wheel), `0.32 → …vllm032`, `0.31 → …vllm031`, `0.30 → …vllm030`, `0.29 → …vllm029` (shipped in the matching earlier wheels).
  - No matching `.so`? QuickReduce is off (with a log line), everything else stays on.
- Non-gfx1030 systems: install succeeds, plugin is a no-op. The host tree is untouched.

## Installation

```sh
# 1) base plugin (any model) - wheel ships in this repository under wheel/
pip install --no-deps wheel/alu_attn-0.9.14-cp312-cp312-linux_x86_64.whl

# 2) optional add-on (Qwen3.8-27B-class models only) - from GitHub Releases
pip install --no-deps alu_qwen3827-0.9.10-py3-none-any.whl
```

- `--no-deps` is intentional. The plugin declares no version pin against vLLM, so install always succeeds. Compatibility is handled at runtime.
- Wheel sha256 (build of record, this repository and the GitHub Release):
  `alu_attn-0.9.14-cp312-cp312-linux_x86_64.whl`
  = `cc04e2603a95285337e4a52bd5d7397be4fc95336da96fecdc7f08fb440d10e8`
  `alu_qwen3827-0.9.10-py3-none-any.whl`
  = `11dc678aa0b90fba53ba32148baad396869be24fde9ffa6124624f02dd439b28`
- The 0.9.14 wheel was rebuilt 2026-11-20 from these exact sources under a neutral build staging path (same kernels, same flags, same torch). The rebuilt binary is the build of record.

### End to end with the repo scripts

```sh
./scripts/vLLM-0.34.0-Build.sh                      # stock vLLM 0.34.0 from source, no docker (~1-2 h)
VENV=./vllm-0.34.0-rocm-build/.venv ./scripts/ALU-v0.9.14-Install.sh
VENV=./vllm-0.34.0-rocm-build/.venv MODEL=/path/to/Qwen3.8-27B \
    ./scripts/vLLM-0.34.0-ALU-v0.9.14-Qwen3.8-27B-fp16-serve.sh
```

- The install script finds the wheel in `wheel/` automatically and self-verifies the install (imports, engine ops, all kernel extensions, QuickReduce, capability report).
- Model note: the Qwen3.8-27B checkpoints referenced by the serve scripts are not hosted on the public Hub; point `MODEL=` at your own copy.
- Verify after install:

```sh
python -c "import vllm, alu_attn; print(vllm.__version__, alu_attn.__version__)"
```

  Then boot a server. Check the boot log for the capability report (one line per
  component: ON/OFF, source, reason) and the "kernel ACTIVE" markers on first use.

## How it works

### Extension points (official only)

1. **`vllm.platform_plugins` → `alu_attn.platform:platform_qualname`**
   Runs while vLLM is still importing, so this module never imports vLLM (a
   circular import would drop the plugin). It detects gfx1030 via torch and
   returns the qualname `alu_attn.alu_platform.ALUPlatform`. vLLM picks this
   out-of-tree platform **before** any builtin. `None` (non-gfx1030 or disabled)
   = stock detection.
2. **`ALUPlatform(RocmPlatform)`** inherits the host's ROCm platform. Methods we
   don't override keep working as vLLM evolves. Overridden:
   - `get_attn_backend_cls` → the wheel's `AluAttentionBackend`
     (an explicit `--attention-backend` flag always wins over the wheel default)
   - `get_device_communicator_cls` → `AluCommunicator` (the all-reduce router)
   - `use_custom_allreduce` → `True` when the custom-AR part is enabled
   - `check_and_update_config` → sets the stock variable
     `VLLM_TRITON_FORCE_FIRST_CONFIG=1` (only if the user hasn't set it)
3. **`vllm.general_plugins` → `alu_attn.plugin:register_alu_plugins`**
   Runs after `import vllm` completes. Registers the out-of-tree kernel
   replacements (fused add+RMSNorm, SwiGLU, GDN prefill fwd_h, general GDN
   decode) and the Triton static winners. Parts are **independent**: master gate
   plus one sub-variable per part.
4. **Add-on entry point** (`alu_qwen3827.plugin:register_addon_plugins`):
   registers the optimized Qwen3.8 model class via the official `register_model`
   API, the layer-level GDN decode swap, and the `vllm.alu_rocm_gemm` custom op
   (one FX graph node, torch.compile-safe in all compile modes).

### All-reduce router

`AluCommunicator.all_reduce` routes by message size:

- **≤ 327,680 bytes → QuickReduce** (native ALU kernel, ~7 µs)
- **above → RCCL**

It intercepts before stock custom all-reduce. That stock path has a known
gfx1030 L2-coherency defect: peer reads of graph-registered intermediates can
see stale data, which corrupts logits and causes repetition loops.

The verified QuickReduce regime (FP quantization, fp16 kernels) is wired in
code, not env vars.

### Kernels (built from scratch for gfx1030, prebuilt `.so` in the wheel)

- **Attention**: custom decode (`_C.dec`), paged decode (`fd_partial` / `fd_combine`), prefill (`fa_forward_phase80_d256`)
- **GEMM**: `m1_ksplit` split-K (M=1), weight-stationary small-M (M=2..12, weight read once for all M tokens), mid-M (0.9.10 line), prefill N-cliff split (2×N of the FFN gate_up shape)
- **GDN**: decode v4 (fp32-native recurrence; the 0.9.14 correctness fix), prefill chunked fwd_h
- **Norm / activation**: fused add+RMSNorm (`fused_norm_k`, 7-8× vs the compiler-generated path), SwiGLU (`alu_silu_and_mul_kernel`)
- **All-reduce**: ALU_AR v7b custom AR (one-phase all-to-all push, parity ping-pong, fence-free) + QuickReduce per vLLM ABI

## Measured performance (0.9.14, Qwen3.8-27B fp16 TP=4, C=1, temp=0, fresh prompts)

Same vLLM 0.34.0+rocm100 venv, same scripts, A/B via `ALU_DISABLE_BACKEND=1`
(stock attention, everything else identical). Median of 3 (small ctx) / 2 (240k) reps.

| scenario | 4× W6800X (XGMI, QuickReduce) | | 4× V620 (PCIe, auto-NCCL) | |
|---|---|---|---|---|
| | **ALU** | stock attn | **ALU** | stock attn |
| decode ~1.1k (t/s)   | **13.5** | 8.4  | **15.8** | 9.4  |
| prefill 8.6k (t/s)   | **1074** | 907  | **1516** | 998  |
| prefill 17k (t/s)    | **1011** | 697  | **1475** | 761  |
| prefill ~249k (t/s)  | **510**  | wedged† | **706**  | wedged† |
| decode ~249k (t/s)   | **11.6** | —    | **13.4** | —    |

† Stock Triton attention did not complete a 249k-token prefill in >30 min on either
rig (repeated JIT recompiles for long-sequence variants); the ALU attention backend
does it in ~6–8 min. Long-context is where this plugin matters most.

## Configuration (environment variables)

All variables are optional. Any of `1/true/yes/on` counts as set; unset =
default. On gfx1030 the default is **ON for every part**; `ALU_FORCE`/
`ALU_FORCE_*` can turn a part on on **any** GPU (where no compiled binary exists
for the arch, the capability report says exactly why; never a silent no-op).
Where both FORCE and DISABLE are set for the same part, **DISABLE wins**.

**Master gates (both packages):**

| Variable | Effect |
|---|---|
| `ALU_DISABLE` | Off the entire plugin: the platform factory returns `None` and vLLM runs exactly as stock. **Do not use this for A/B on gfx1030**: stock vLLM 0.34 does not boot on gfx1030 (a cutlass family-capability false positive hangs the workers — the ALU platform carries the fix), verified 2026-12-02 on two rigs. For "stock attention, everything else on" A/B use `ALU_DISABLE_BACKEND=1` (boots normally; expect slow first-run Triton JIT and pathological long-context behavior — see Measured performance). |
| `ALU_FORCE` | Force the full ALU path ON regardless of detected GPU. |

**Base-wheel parts (`alu-attn`):**

| Variable pair | Component | Fallback when off |
|---|---|---|
| `ALU_DISABLE_BACKEND` / `ALU_FORCE_BACKEND` | ALU attention backend (decode/prefill/paged) | host platform's stock backend |
| `ALU_DISABLE_QUICK_REDUCE` / `ALU_FORCE_QUICK_REDUCE` | native QuickReduce all-reduce (≤ 327,680 B) | custom AR / RCCL |
| `ALU_DISABLE_CUSTOM_AR` / `ALU_FORCE_CUSTOM_AR` | custom all-reduce (ALU_AR) | RCCL |
| `ALU_DISABLE_TRITON_PIN` / `ALU_FORCE_TRITON_PIN` | wheel-first Triton static winners (`VLLM_TRITON_FORCE_FIRST_CONFIG=1`) | stock Triton autotune |
| `ALU_DISABLE_NORM` / `ALU_FORCE_NORM` | fused add+RMSNorm kernel | stock norm |
| `ALU_DISABLE_ACT` / `ALU_FORCE_ACT` | from-scratch SwiGLU kernel | stock activation |
| `ALU_DISABLE_GDN_PREFILL` / `ALU_FORCE_GDN_PREFILL` | GDN prefill fwd_h kernel | stock chunked prefill |
| `ALU_DISABLE_GDN_DECODE` / `ALU_FORCE_GDN_DECODE` | general GDN decode kernels (conv + recurrence; TP 1/2/4/8; for GDN models without the add-on) | stock GDN decode |

**Add-on parts (`alu-qwen3827`, Qwen3.8-27B-class only):**

| Variable pair | Component | Fallback when off |
|---|---|---|
| `ALU_DISABLE_GDN_DECODE` (add-on) / `ALU_FORCE_GDN_DECODE` | Qwen3.8 GDN decode kernel v4 (fp32-native) | general-wheel / stock path |
| `ALU_DISABLE_GEMM` / `ALU_FORCE_GEMM` | Qwen3.8 GEMM dispatch (skinny M=1, small-M M=2..12, prefill N-cliff split) | stock GEMM |

Known limitation: the general-wheel and add-on GDN-decode parts share the
`ALU_DISABLE_GDN_DECODE` name and are not independently toggleable.

**Runtime toggles (not policy variables):**

| Variable | Effect |
|---|---|
| `ALU_GDN_DECODE_NONFUSED` | 0.9.14+ GDN decode routing. Default (`unset`/`1`): non-fused fp32-native v4 (the shipped correctness path). `0`: legacy fused decode path (requires an fp16 SSM state). |
| `ALU_DISPATCH_DEBUG` | `1` = per-rank dispatch counters in the log (runtime proof of kernel engagement). Debug aid only; does not change behavior. |

**Legacy in-tree configuration.** The wheel also bundles a legacy plugin module
(`alu_attn.gfx1030_plugin`) for modified vLLM builds that read the
`VLLM_ROCM_GFX1030_*` configuration family (GDN dispatch, GEMM hooks, attention
tunings, QuickReduce selection). Stock vLLM has none of these variables, and the
current plugin code neither sets nor reads them. On stock vLLM, all activation
is wired in code by the platform class.

## Repository layout

- `wheel/`: the `alu_attn` 0.9.14 package exactly as shipped (the cp312 wheel artifact, its expanded Python sources + prebuilt gfx1030 `.so` files, and the dist-info). The expanded tree matches the wheel byte for byte, with one disclosed exception in Known issue below.
- `src/alu_ar/`: the custom all-reduce kernel development line (sources v1 → v7b + build recipes). Compiled intermediates are not committed; the `.gitignore` keeps them out.
- `addons/alu_qwen3827/`: the optional Qwen3.8-27B add-on source (wheel distributed via GitHub Releases)
- `scripts/`: build (stock vLLM 0.34.0 from source), install, and serve entry points, all parameterized and self-verifying
- root `.hip` files: standalone kernel sources, one per shipped kernel: `alu_skinny_v2_hip` + `alu_skinny_smallm` (split-N skinny GEMM), `alu_smallm_ext` / `alu_midsm` + `alu_midsm_ext` (weight-stationary small-M and mid-M GEMM), `alu_fusednorm_hip` (fused add+RMSNorm), `alu_siluact_hip` (SwiGLU), `gdn_fwd_h_hip` (GDN prefill)

## Known issue (0.9.14 wheel binary)

The shipped wheel embeds a pre-fix copy of `flash_attn_interface.py`: `_kv_can_be_strided` references `BR` without defining it (latent `NameError`). It is only reachable through the flash-attn compatible wrapper API, not through the vLLM plugin paths (attention, GEMM, GDN, AR), which call the engine ops directly; every in-repo validation run uses the plugin paths. The fix (`BR = 32`, matching the D-split kernel tile) is in the repository tree and lands in the wheel with the next release.

## Release history (git tags)

| Tag | Date | Highlights |
|---|---|---|
| 0.6.0 | 2026-10-04 | FlashAttention HIP kernels for RDNA2 (gfx1030) |
| 0.6.2 | 2026-10-05 | vLLM adapter MTP support (KV-shared draft layers) |
| 0.7.1 | 2026-10-13 | FlashAttention kernels (nsplit schedule, verified rebuild) |
| 0.8.0 / 0.8.5 | 2026-10-19 | GDN decode primitive line; gdn_prefill v3 kernels (≈2× Triton); GEMM/skinny hooks |
| 0.8.6 / 0.9.2 | 2026-10-20 | vLLM platform plugin for gfx1030 (env-config + bundled QuickReduce) |
| 0.9.1 | 2026-10-21 | out-of-tree platform + add-on baseline (official extension points only) |
| 0.9.3 | 2026-10-24 | Fused RMSNorm + GEMM custom-op wrap (torch.compile-safe in all modes) |
| 0.9.4 | 2026-10-24 | GDN prefill fwd_h kernel (out-of-tree CustomOp) |
| 0.9.5 | 2026-10-24 | From-scratch SwiGLU activation kernel |
| 0.9.7 | 2026-10-25 | GDN decode v3 (coalesced conv + register-resident recurrence); beats stock in-server; TP 1/2/4/8; weight-stationary small-M GEMM (M=2..12) |
| 0.9.10 | 2026-10-25 | Mid-M weight-stationary GEMM (M=13..24) |
| 0.9.11 | 2026-10-26 | vLLM 0.32.0 compatibility (byte-identical `.so` set to 0.9.10) |
| 0.9.12 | 2026-10-27 | From-scratch ALU_AR v5 QuickReduce; enables custom AR on vLLM 0.32 |
| 0.9.13 | 2026-10-27 | One-stage remote-read AR v7b (512 threads) |
| 0.9.14 | 2026-10-28 | GDN decode routed to non-fused v4 (fp32-native). Fixes vLLM 0.32.0 state corruption (fused kernel was fp16-only vs the fp32 in-server SSM state). `_C` byte-identical to 0.9.13. |

## Validation discipline

Every kernel ships only after:

- Three-way numerical verification: stock kernel + independent fp32 reference + constant-input trap (at all supported TP sizes).
- In-server engagement proof: kernel names present in the GPU profiler trace, per rank, zero fallback warnings.
- End-to-end benchmark vs the stock-vLLM baseline at 1k/64k/245k contexts.
- Clean boot with the capability report reviewed.

Where a from-scratch kernel cannot beat stock (documented boundary, e.g. large-M
prefill GEMM), the stock path is kept.

## License

Apache-2.0 (see `LICENSE`). Source files carry `SPDX-License-Identifier: Apache-2.0` headers; all packages and wheels in this repository are licensed under Apache-2.0.
Copyright 2026 Faisal Biyari.
