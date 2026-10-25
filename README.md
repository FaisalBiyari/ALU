# ALU-Attention 0.9.9 — small-M skinny GEMM extended to M=2..12 (gfx1030)

General wheel (0.9.9) = 0.9.8 with the weight-stationary small-M decode GEMM
(`alu_attn/smallm_ext`) extended from M in {2,3,4,8} to M in {2..12}. Installs with
stock vLLM via official extension points only (zero monkey-patches). gfx1030
default-on; OFF via ALU_DISABLE / ALU_DISABLE_GEMM.

## 0.9.9 change: small-M kernel M=2..12
Weight-stationary: one 32-wide wave per OUTPUT ROW computes ALL M dot-products in
one pass, reading the weight ONCE (vs stacked M=1 re-reading it M times). M=2..12
compiled; P in {1,2,4}. fp16 in/out, fp32 accumulate.
  export: smallm_ext.smallm_mm(W[N,K] fp16, X[M,K] fp16, M, N, K, P) -> [M,N] fp16
Sources: alu_skinny_smallm.hip (kernel, M templated), alu_smallm_ext.hip (pybind).

## Verified (2026-10-25, gfx1030 W6800X x4)
- Torch verifier: rel-err 2-4e-4 (fp16-correct), 0 NaN, ALL M=2..12 x all 6
  Qwen3.8-27B TP4 decode shapes.
- Per-call vs torch.mm (rocBLAS proxy): M=5,6,7 WIN all 6 shapes (1.11-4.53x);
  M=8,9 mixed (lose lm_head 0.97/0.88); M=10,11,12 lose big shapes (register/LDS
  spill) -> Qwen3.8 add-on 0.9.5 routes M=2..7 to small-M, M=8..12 to stock.
- In-server (general 0.9.9 + Qwen3.8 add-on 0.9.5, ctx 1024 decode-128 MTP:0):
  C=5 AGG 48.34->77.83 (+61%), C=6 54.33->85.48 (+57%), C=7 60.41->88.77 (+47%);
  C=8/12 unchanged (stock control).

## Install
  pip install wheel/alu_attn-0.9.9-cp313-cp313-linux_x86_64.whl
Wheel sha256: 52483589739fb2c60db0753757d86a4997ee622ea8a18a6d077f1b4ad9d806bb
