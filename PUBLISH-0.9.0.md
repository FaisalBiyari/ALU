# ALU Attention 0.9.0 — Publish Notes

**Line:** Tier-1 vLLM platform plugin (the "pip-installable, fully replaces the
gfx1030 path" deliverable). Built on the 0.8.5 kernel line (kernels
byte-identical to 0.8.5 — this release is packaging + plugin, no kernel change).

## What 0.9.0 adds over 0.8.5
- `alu_attn/gfx1030_plugin.py` — `register()` for the `vllm.platform_plugins`
  entry point `alu_attn_gfx1030`. On gfx1030 it: detects the arch, sets the 14
  runtime env vars (GDN decode v4 + prefill v3, Opt-24 GEMM split-N + skinny +
  WVSPLITK, WIDE_UA, SPLITKV, quick-reduce + custom AR + its 2 precision knobs,
  static-winner Triton pin), and points `VLLM_ROCM_GFX1030_QUICK_REDUCE_SO` at the
  bundled `.so`. Never raises, idempotent, no-op off-gfx1030, respects user env.
- `alu_attn/quickreduce/qr_gfx1030_vllm031.so` (11.95 MB) — the quick-reduce
  all-reduce `.so`, now bundled in the wheel (drops the prior-stack-tree dependency).
- `pyproject.toml`: version 0.9.0, `[project.entry-points."vllm.platform_plugins"]`,
  `[tool.setuptools.package-data] alu_attn = ["quickreduce/*.so"]`.
- `setup.py`: version 0.9.0, `package_data` + `include_package_data`.

## Wheel (validated, ready to publish)
- File: `alu_attn-0.9.0-cp313-cp313-linux_x86_64.whl` (12,184,813 B)
- sha256: `e428383f1241476e53ecdd05d54826746cbf9990aa30d513294c9a3c714ef726`
- 24 entries; `_C.cpython-313-x86_64-linux-gnu.so` (27.4 MB) + quick-reduce `.so`
  (11.9 MB) + plugin + all Python.

## Validated (2026-10-19/20, LinuxAI-01, 4x W6800X gfx1030)
- From-scratch: `pip install alu-attn` → vLLM entry-point discovery → `register()`
  → Qwen3.8-27B fp16 TP4 boot @8200 with **no manual env / no backend flag** →
  ALU_ATTN active + wheel-bundled quick-reduce loaded + quality probe PASS.
- Parity vs canonical prior-stack 0.11.1: 1k prefill 1382.5 vs 1380.4; 245k ttft 400.6s
  vs 414.6s (3.4% faster); decode par.
- Head-to-head vs Triton (TRITON_ATTN forced): 1k prefill +6.0%, 245k prefill
  +12.9%, 245k ttft 11.5% faster.
- Full detail: Obsidian "ALU Attention vLLM gfx1030 Plugin — Master Guide.md" §7.

## Install (production path — prior-stack tree)
```
pip install <wheel>            # or: pip install .  (builds from this tree)
```
Then serve with the prior-stack 0.11.1 tree's serve script. The plugin auto-activates the
gfx1030 path; the prior-stack tree's in-tree `AluAttentionBackend` + GDN-ALU dispatch are
what read the env the plugin sets. (Tier-2 = inject all of that into stock vLLM —
see "Tier-2 Stock-vLLM Injection Plan".)

## Known scope
- Tier-1: works on the **prior-stack** vLLM tree (0.11.x). On stock upstream vLLM the
  plugin sets env but there is no in-tree backend/GDN-dispatch to read it — that
  is the Tier-2 injection (not in 0.9.0).
- Kernels are gfx1030/RDNA2-specific; no-op on other arches.
- Bundled quick-reduce `.so` is built for vllm031 (vLLM 0.31.0 / torch 2.14+rocm).
