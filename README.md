# This tree is a PUBLISHABLE SOURCE TREE for alu_attn 0.9.3.

Two kinds of artifacts, deliberately both present:

1. `alu_attn/` -- the EXACT shipped wheel package, extracted byte-for-byte from
   `/sync/whl/alu_attn-0.9.3-cp313-cp313-linux_x86_64.whl`. Prebuilt .so files are
   included so the package is INSTALLABLE AS-IS on gfx1030 hosts. This guarantees
   the published tree ships exactly what was verified (sha256-matched wheel).

2. `kernels/` -- the from-scratch gfx1030 HIP source(s) this version contributed,
   and `build/build_0.9.0.9.3.py` -- the proven build script. `pyproject.toml` is the
   declarative recipe (compile the gfx1030 kernels, then graft the prebuilt .so
   into a base wheel). Rebuilding a kernel from `kernels/` reproduces the shipped
   .so; the prebuilt .so is kept as the canonical artifact.

Entry points (official vLLM extension points, zero monkey-patch):
  [vllm.platform_plugins]   alu_attn = alu_attn.platform:platform_qualname
  [vllm.general_plugins]    alu_attn = alu_attn.plugin:register_alu_plugins


## This version (0.9.3)
Fused add+RMSNorm OOT kernel (fusednorm_ext.so) via torch.library custom op + op_registry_oot CustomOp swap (GemmaRMSNorm/RMSNorm). First kernel of the rev-C 100%-stock-replacement program.

