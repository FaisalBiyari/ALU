# alu-qwen3827

Development version: **0.10.0a1**, paired with `alu-attn==0.14.0a1`.
The previously published add-on is 0.9.16, paired with engine 0.13.3.

Optional **out-of-tree optimized Qwen3.8-27B** (`Qwen3_5ForConditionalGeneration`)
add-on for the base `alu-attn` wheel, using out-of-tree vLLM integration.
The engine also uses selected runtime overrides. Separate, optional host compatibility builds patch pinned vLLM source for qualification; the add-on does not itself install or patch vLLM.

## What it does (gfx1030, only when the base alu-attn is active)
- **GDN decode** — eligible native `_C.gdn_dec` / `gdn_dec_v4` paths.
- **GEMM** — eligible split-N skinny GEMM on the FFN gate_up `(8704,5120)` N-cliff
  (prefill-only, n>=128; otherwise delegates to the host path).
- **Logits** — eligible FP16-head decode optimization; FP32 output is preserved by default.

Earlier observations are not current-revision qualification. Model-level
numerical and performance qualification remains pending; no speedup or
universal host-equivalence guarantee is made.
- **Model arch anchor** — `register_model("Qwen3_5ForConditionalGeneration", …)`
  with a LOUD incompatibility guard (refuses on host-vLLM signature drift).

## Scope notes
- **Base presence check (0.9.10)** — the capability report's `base alu-attn on`
  line now performs a real import check of the base wheel (0.9.9 checked only
  env-gates + gfx1030, which read True even when the base was not installed).
  Parts default to off when the base is absent; the report prints the reason
  (native engine unavailable / `ALU_DISABLE master` / hardware ineligible).
- **GDN prefill (0.9.9, vLLM 0.34+)** — on 0.32 the prefill dispatch was a free
  FLA function (no hook; the 0.9.8 add-on reported it as out of scope). On 0.34
  it is a CustomOp (`ChunkGatedDeltaRule`) reachable via the OOT registry — and
  the prefill ALU kernel already lives in the **base** wheel (0.9.4+: OOT
  CustomOp swap grafting the `gdn_fwd_h_ext` kernel into the stock chunked
  prefill). Precedence: the general (base) wheel owns the part; this add-on
  **defers** and prints a truthful one-boot report (part gate state + predicted
  base state). It registers no prefill OOT of its own: a competing or no-op OOT
  would mask the base's kernel-backed OOT (the add-on's EP runs first).
- Gated by class-name OOT swap is GLOBAL; every part re-checks policy + shape +
  dtype at call time and delegates to the exact stock path when off.
- **Policy**: `ALU_DISABLE` (master) + `ALU_DISABLE_GDN_DECODE` /
  `ALU_DISABLE_GDN_PREFILL` / `ALU_DISABLE_GEMM`; `ALU_FORCE` /
  `ALU_FORCE_*` allow explicit compatibility opt-in on visible ROCm devices.
  `HSA_OVERRIDE_GFX_VERSION=10.3.0` remains supported. DISABLE wins over FORCE;
  missing binaries and incompatible ABIs still prevent activation.

## Install
Build the matching engine and add-on from the same checkout. Install both local
wheels into an already provisioned Python 3.12 / vLLM 0.34.0 ROCm environment.
The development add-on declares the exact engine version as a dependency.
Do not combine it with the previous release wheels. vLLM is provisioned
separately, not installed by this optional plugin. From the source checkout,
follow the managed development deployment and qualification procedure in
[docs/DEPLOYMENT.md](../../docs/DEPLOYMENT.md) and [docs/RELEASE_READINESS.md](../../docs/RELEASE_READINESS.md).
