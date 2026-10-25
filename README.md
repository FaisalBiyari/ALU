# ALU-Attention 0.9.8 — weight-stationary small-M skinny GEMM (gfx1030)

General wheel (0.9.8) = 0.9.7 + the model-agnostic small-M decode GEMM kernel
(`alu_attn/smallm_ext`). Installs with stock vLLM via official extension points
only (zero monkey-patches). gfx1030 default-on; OFF via ALU_DISABLE / ALU_DISABLE_GEMM.

## 0.9.8 change: small-M (2-16 concurrency) skinny GEMM
Weight-stationary kernel: one 32-wide wave per OUTPUT ROW computes ALL M
dot-products in a single pass, reading the weight ONCE (vs stacked M=1, which
re-reads the weight M times). M in {2,3,4,8}; P in {1,2,4}; K%P==0. fp16 in/out,
fp32 accumulate.
  export: smallm_ext.smallm_mm(W[N,K] fp16, X[M,K] fp16, M, N, K, P) -> [M,N] fp16
Sources: alu_skinny_smallm.hip (kernel), alu_smallm_ext.hip (pybind).

## Verified (2026-10-25, gfx1030 W6800X x4)
- Torch verifier: rel-err 1.6e-4..5.0e-4 (fp16-correct), 0 NaN, ALL-PASS across all
  6 Qwen3.8-27B TP4 decode shapes x M=2/3/4/8.
- In-server (general 0.9.8 + Qwen3.8 add-on 0.9.4, ctx 1024, decode-128, MTP:0):
  C=2 AGG 31.59->43.96 (+39%), C=3 37.30->57.84 (+55%), C=4 41.12->69.55 (+69%).
  Per-request holds 28.5-29.9 t/s across concurrency (93% of single at C=4).
  Kernel-name proof: the add-on decode op launches alu::mM_ksplit<2,2> at n=2.

## Install
  pip install wheel/alu_attn-0.9.8-cp313-cp313-linux_x86_64.whl
Wheel sha256: 077088f44f860b61c1cfeb3d82e330d0e51aa0f28927cca3c3cc20e6aac6cb07
