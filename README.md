# ALU-Attention 0.9.10 — weight-stationary mid-M GEMM M=13..24 (gfx1030)

General wheel (0.9.10) = 0.9.9 with the weight-stationary GEMM extended from
M=2..12 (smallm_ext) up to M=13..24 (new alu_attn/midsm_ext). Installs with stock
vLLM via official extension points only (zero monkey-patches). gfx1030 default-on;
OFF via ALU_DISABLE / ALU_DISABLE_GEMM.

## 0.9.10 change: midsm_ext kernel (M=13..24)
Same proven weight-stationary design as smallm_ext (one 32-wide wave per OUTPUT ROW
computes ALL M dot-products in one pass, reading the weight ONCE), with the M
dispatch extended to 13..24 (all instantiated). fp16 in/out, fp32 accumulate,
P in {1,2,4}.
  export: midsm_ext.midsm_mm(W[N,K] fp16, X[M,K] fp16, M, N, K, P) -> [M,N] fp16
Sources: alu_midsm.hip (kernel, M templated 13..24), alu_midsm_ext.hip (pybind).

## Verified (2026-10-25, gfx1030 W6800X x4)
- Correctness: rel-err 3.3e-4..7.6e-4 (fp16-correct), 0 NaN, ALL M=13..24 x all 6
  Qwen3.8-27B TP4 shapes (midsm_13_24.py + midsm_ptable.py).
- P-table: P=1 wins all 6 shapes at every M=16..24 (1.32x-3.83x vs F.linear).
  M=13/14/15 are the design's occupancy cusp (shape-dependent P optimum, no clean
  single P; M=14 qkv is a 5% loss either way).
- => The Qwen3.8 add-on (0.9.8) routes M=16..24 -> midsm(P=1); M=13..15 + M=25..127
  stay on stock F.linear (documented boundary, not a shipped loss).
- Closes the 13-40 concurrency decode path's low half (M=16..24), which was the last
  stock-GEMM range in the MTP:0 decode dispatch before this.

## Install
  pip install wheel/alu_attn-0.9.10-cp313-cp313-linux_x86_64.whl
Wheel sha256: 3e3cc41ee9f1ac32a5021840922f13b2dbe5d3198df99ffe3dd4252cfdf8b23d
