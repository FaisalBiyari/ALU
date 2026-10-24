# alu_attn CHANGELOG

## 0.9.5
- SwiGLU silu_and_mul kernel (siluact_ext.so), from scratch; opaque vllm.alu_siluact custom op + OOT CustomOp swap (SiluAndMul). 5.65x vs inductor at decode (d=4352).
- Official vLLM extension points only (platform_plugins + general_plugins); ZERO
  monkey-patching; never touches the host vLLM tree.
- gfx1030 default-on; OFF via ALU_DISABLE (+7 sub-vars), ON-any-GPU via ALU_FORCE.
- Shipped wheel: `alu_attn-0.9.5-cp313-cp313-linux_x86_64.whl`
  sha256 `797348cd2597b94d9d27a300c8ea902cdd086754f19a58f5845e296042f3911a`
- Prebuilt gfx1030 .so included under alu_attn/ (installable as-is); from-scratch
  HIP sources under kernels/ + proven build script under build/.
