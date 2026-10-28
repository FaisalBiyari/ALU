# ALU-Attention 0.9.14 — GDN decode fp32-native (v4) routing (gfx1030)

General wheel (0.9.14) = 0.9.13 + ONE pure-Python change to
alu_attn/gdn_decode.py: the pure-decode override now routes to stock
causal_conv1d_update + alu_attn._C.gdn_dec_v4 (fp32-NATIVE) instead of
gdn_decode_fused (fp16-only — it corrupted the fp32 in-server GDN SSM state
on vLLM 0.32.0 -> repetition loop from token 2). The _C .so is
BYTE-IDENTICAL to 0.9.13 (sha256 a1537caa...cc26ad): no HIP rebuild.

Gate: ALU_GDN_DECODE_NONFUSED (unset/1 = v4, default; 0 = legacy fused path,
which requires an fp16 SSM state). One-shot "gdn_dec_v4 (NON-FUSED,
fp32-native) kernel ACTIVE" marker on first pure-decode call.

## Verified (2026-10-28, gfx1030 W6800X x4, Qwen3.8-27B, vLLM 0.32.0, TP4)
- In-server: v4 ACTIVE 4/4 ranks (ssm_state=torch.float32, H=4 HV=12
  K=V=128), 0 override errors, 3/3 greedy text smoke CLEAN (no loop).
- Isolated (iso6/iso7, real Qwen3.8 weights, fp32 state, TP4 per-rank):
  state max_abs 1.2e-7, out <= 1.5e-5, 0 NaN.
- Pure-stock control (ALU_DISABLE_GDN_DECODE=1): clean text — corruption was
  100% the ALU fused kernel, not a 0.32.0 regression.

## Install
  pip install wheel/alu_attn-0.9.14-cp313-cp313-linux_x86_64.whl
Wheel sha256: abfcabbae0d1442a199f20b84381163dd5fb4683289748786f61cc214d5156ba
