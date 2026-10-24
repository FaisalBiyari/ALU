# alu_attn CHANGELOG

## 0.9.3
- Fused add+RMSNorm OOT kernel (fusednorm_ext.so) via torch.library custom op + op_registry_oot CustomOp swap (GemmaRMSNorm/RMSNorm). First kernel of the rev-C 100%-stock-replacement program.
- Official vLLM extension points only (platform_plugins + general_plugins); ZERO
  monkey-patching; never touches the host vLLM tree.
- gfx1030 default-on; OFF via ALU_DISABLE (+7 sub-vars), ON-any-GPU via ALU_FORCE.
- Shipped wheel: `alu_attn-0.9.3-cp313-cp313-linux_x86_64.whl`
  sha256 `efeb6c6451fc75e371f414a508cf0c38e64b892478785b6b7baa619ff95e70cc`
- Prebuilt gfx1030 .so included under alu_attn/ (installable as-is); from-scratch
  HIP sources under kernels/ + proven build script under build/.
