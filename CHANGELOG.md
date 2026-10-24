# alu_attn CHANGELOG

## 0.9.4
- GDN chunked-prefill fwd_h (state-update) kernel (gdn_fwd_h_ext.so), from scratch; wire OOT CustomOp chunk_gated_delta_rule in the general wheel + ALU_DISABLE_GDN_PREFILL gate.
- Official vLLM extension points only (platform_plugins + general_plugins); ZERO
  monkey-patching; never touches the host vLLM tree.
- gfx1030 default-on; OFF via ALU_DISABLE (+7 sub-vars), ON-any-GPU via ALU_FORCE.
- Shipped wheel: `alu_attn-0.9.4-cp313-cp313-linux_x86_64.whl`
  sha256 `9cf0b739c367a3543ca4a66c9f597b92373fff0cbd49eeb433c89d70cc349143`
- Prebuilt gfx1030 .so included under alu_attn/ (installable as-is); from-scratch
  HIP sources under kernels/ + proven build script under build/.
