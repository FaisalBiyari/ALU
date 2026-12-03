# ALU Platform

**High-performance inference kernels for vLLM on AMD RDNA2 (gfx1030) GPUs.**

pip-installable vLLM plugins. They replace stock attention, 4-bit GPTQ linear
(W4A16), GEMM, GDN (linear attention), norm/activation, and all-reduce paths
with gfx1030 HIP kernels.

- Runs on **unmodified, stock vLLM**. No fork, no source edits, no monkey-patching.
- Uses only vLLM's official out-of-tree extension points.
- On gfx1030 the ALU path is **on by default**.
- Every component can be disabled or forced via environment variables.
- One boot log line per component says what is active and why.

## Packages

| Package | Scope |
|---|---|
| `alu-attn` (this repository) | Base plugin, model-agnostic: ALU attention backend, **W4A16 GPTQ linear replacement**, GEMM kernel family, GDN decode/prefill kernels, fused RMSNorm, SwiGLU activation, QuickReduce + custom all-reduce. Works with any model vLLM supports. |
| `alu-qwen3827` (optional, distributed alongside) | Add-on for Qwen3.8-27B-class models: shape-tuned GDN decode kernel, GEMM dispatch, optimized model class registration. |

Priority:

- The wheel beats in-tree components (an activated out-of-tree platform is chosen before any builtin; `register_model` overrides explicitly).
- Where both cover a path, the general wheel beats the add-on.

## Requirements

- AMD RDNA2 GPU (**gfx1030**). Validated on 4× Radeon Pro W6800X / W6900X-class nodes, TP 1/2/4/8. The W4A16 kernel path serves all gfx10-series.
- Linux + ROCm (torch with ROCm support).
- **Python 3.12** (current wheels are cp312).
- **vLLM 0.34.0** (ROCm) — the validated public stack; reproduce it exactly with `scripts/vLLM-0.34.0-Build.sh` (uv + AMD wheels: torch 2.13.0+rocm10.0.0, ROCm SDK 10.0.0, pinned ROCm Triton fork).
  - The QuickReduce `.so` is mapped per vLLM ABI inside `alu_attn/quickreduce/`.
  - No matching `.so`? QuickReduce is off (with a log line), everything else stays on.
- Older vLLM (0.30–0.32) or Python 3.13: use the matching 0.9.x wheel line (see Release history).
- Non-gfx1030 systems: install succeeds, plugin is a no-op. The host tree is untouched.

## Installation

```sh
# 1) base plugin (any model)
pip install --no-deps alu_attn-0.13.0-cp312-cp312-linux_x86_64.whl

# 2) optional add-on (Qwen3.8-27B-class models only)
pip install --no-deps alu_qwen3827-0.9.10-py3-none-any.whl
```

- `--no-deps` is intentional. The plugin declares no version pin against vLLM, so install always succeeds. Compatibility is handled at runtime.
- Ready-made environment? Run `scripts/ALU-v0.13.0-Install.sh <venv>` (wheel discovery, entry-point verification) and `scripts/vLLM-0.34.0-ALU-v0.13.0-*-serve.sh` (self-checking launcher + health gate).
- Wheel sha256 (build of record, this repository):
  `alu_attn-0.13.0-cp312-cp312-linux_x86_64.whl`
  = `02618f6f3f422b1b0e676e98c2741f1e92bbf92a9771e2eead5e29f2592b5b12`
  `alu_qwen3827-0.9.10-py3-none-any.whl`
  = `11dc678aa0b90fba53ba32148baad396869be24fde9ffa6124624f02dd439b28`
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
   decode, W4A16 GPTQ linear) and the Triton static winners. Parts are **independent**: master gate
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
- **W4A16 (GPTQ 4-bit linear, new in 0.13.0)**: from-scratch `alu_gemv` split-K LDS decode (small M) + `alu_w4a16` tiled prefill (v2b/K.8), behind ONE torch custom-op leaf (torch.compile- and CUDA-graph-safe, zero Python branch logic). Default-FIRST kernel on gfx10-series; stock chain keeps priority elsewhere.

### W4A16 measured (bench harness: cold prompts, salted, 512 output tokens, C=1)

| Rig | TP | 1K pre/dec | 8K pre/dec | 255K pre/dec |
|---|---|---|---|---|
| 4× W6800X XGMI | 4 | **1194 / 41.5** | **1447 / 40.3** | **541 / 24.8** |
| 2× W6800X XGMI | 2 | 683 / 27.0 | 757 / 26.1 | 294 / 14.9 |
| 2× W6900X XGMI | 2 | 947 / 29.2 | 1074 / 28.1 | 425 / 16.1 |
| stock chain (Triton W4A16), same pair | 2 | 110 / 10.6 | 112 / 10.5 | 97 / 8.2 |

t/s = tokens/s (prefill rate at that context; decode per stream). Checkpoint is **drop-in identical** to the stock path: symmetric (`uint4b8`) and asymmetric (`uint4`) GPTQ zero conventions are handled at load; `desc_act=True` checkpoints are refused loudly, not silently mis-computed.

## Configuration (environment variables)

All variables are optional. Any of `1/true/yes/on` counts as set; unset =
default. On gfx1030 the default is **ON for every part**; `ALU_FORCE`/
`ALU_FORCE_*` can turn a part on on **any** GPU (where no compiled binary exists
for the arch, the capability report says exactly why; never a silent no-op).
Where both FORCE and DISABLE are set for the same part, **DISABLE wins**.

**Master gates (both packages):**

| Variable | Effect |
|---|---|
| `ALU_DISABLE` | Off the entire plugin: the platform factory returns `None` and vLLM runs exactly as stock. Note: on stock vLLM the ALU platform also carries a gfx1030 boot fix (a cutlass family-capability false positive). For "stock attention, everything else on" A/B runs, use `ALU_DISABLE_BACKEND=1` instead. |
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
| `ALU_W4A16_DISABLE` (alias `ALU_DISABLE_W4A16`) | W4A16 GPTQ linear kernel (default-first on gfx10-series) | stock linear chain (TritonW4A16 on gfx1030) |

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
| `ALU_W4A16_APPEND` | `1` = register the W4A16 kernel but keep stock chain priority (A/B debugging). |
| `ALU_W4A16_EXT` | path override for the W4A16 `.so` (default: the copy bundled inside the wheel — never needs setting). |
| `ALU_W4A16_ZERO_CONVENTION` | `host` (default): standard vLLM qzeros convention, drop-in with stock-quantized checkpoints. `legacy`: raw passthrough for pre-repacked checkpoints. |

**Legacy in-tree configuration.** The wheel also bundles a legacy plugin module
(`alu_attn.gfx1030_plugin`) for modified vLLM builds that read the
`VLLM_ROCM_GFX1030_*` configuration family (GDN dispatch, GEMM hooks, attention
tunings, QuickReduce selection). Stock vLLM has none of these variables, and the
current plugin code neither sets nor reads them. On stock vLLM, all activation
is wired in code by the platform class.

## Repository layout

- `wheel/`: the `alu_attn` package exactly as shipped (Python sources + prebuilt gfx1030 `.so` files), the dist-info, and the wheel artifact
- `src/alu_ar/`: the custom all-reduce kernel development line (v1 → v7b) with its build scripts; `qr_gfx1030_vllm032.so` is the shipped vLLM-0.32 AR
- root `alu_midsm*.hip`: mid-M weight-stationary GEMM kernel (0.9.10 line)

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
| 0.13.0 | 2026-12-03 | **W4A16 GPTQ linear replacement** default-first on gfx10-series (from-scratch split-K decode + K.8 prefill; up to 9.6× prefill / 2.8× decode vs stock chain, cold-C1 measured). cp312 line, validated on the vLLM 0.34.0 public stack. Base engine `.so` set byte-identical to 0.9.14. |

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
