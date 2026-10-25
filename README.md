# ALU-Attention 0.9.7 — GDN decode (gfx1030), TP 1/2/4/8

General wheel: installs with stock vLLM (any 0.3x) via official extension
points only (CUDA-key torch.library override of qwen_gdn_attention_core).
Zero monkey-patches. gfx1030 default-on; OFF via ALU_DISABLE /
ALU_DISABLE_GDN_DECODE.

## 0.9.7 GDN decode (this version's change)
Two from-scratch gfx1030 kernels replace stock's TWO Triton GDN-decode
kernels (causal_conv1d_update + fused_recurrent_gated_delta_rule_packed_decode)
on the pure-decode path:
  A) alu_gdn_conv_update   grid (D/64, B) x 64 thr  — one thread per channel,
     in-place width-4 causal conv + silu + conv_state left-shift, conv_b=None
     (bias-less conv1d, e.g. Qwen3.8) -> 0.0 bias term
  B) alu_gdn_recurrent     grid B*HV x 512 thr (32 groups x 16 lanes) —
     register-resident fp16 state (float4 coalesced), 16-lane row-dot reduce,
     delta-rule recurrence (L2-norm, gated decay, beta update, post-update o)
TP-generic: D = 2*H*K + HV*V and the v-offset are derived at runtime from the
per-rank H/HV (Qwen3.8-27B: TP1 16/48, TP2 8/24, TP4 4/12, TP8 2/6; K=V=128).
Any other head-dim / non-divisible GQA ratio -> delegate to stock.

## Verified (2026-10-25, gfx1030 W6800X x4)
- 3-way oracle (ALU vs stock vs fp32): with-bias 9.042e-04, no-bias(None)
  7.849e-04; conv_state bit-exact; constant-input trap finite+nonzero.
- TP sweep ALL-TP PASS (1/2/4/8), deterministic (race-free: conv grid B is one
  writer per (channel,token); recurrence runs after conv on the same stream).
- In-server (Venv G, stock vLLM 0.31.0 + alu_attn 0.9.7, no add-on, TP4):
  conv 2.954us (stock 3.701) x1.25 faster, recurrence 8.358us (stock 8.663)
  x1.04 faster, pair 11.312us (stock 12.364) x1.09 faster. Both ALU kernels
  fire on all 4 ranks; both stock kernels absent.

## Install
  pip install wheel/alu_attn-0.9.7-cp313-cp313-linux_x86_64.whl
Wheel sha256: cad06419bd80506bafd8a4fa798428c05c09fb124a31c93bf7ca04fc2a060c25
