# Validation

What was checked for 0.6.2 and how to reproduce. Decode ABI is **3**.

## 0.6.2 changes (the only delta vs 0.6.0)

- One hunk in `integrations/vllm/alu_attn.py` (vLLM adapter):
  KV-shared layers (MTP assistant drafts, `is_kv_shared_layer=True`) route to the
  paged `_C.dec` path instead of the fresh-prefill fast path.
- Native HIP kernels: **unchanged**. ABI 3. Same wheel.

## MTP — GPU verified (gfx1030, 4× W6800X, TP4, vLLM 0.30.0, fp16)

- **gemma-4-31B-it + assistant MTP (K=2):** health OK, ALU 4/4 ranks, real chat
  requests OK. KV pool 378,786 tokens, 1.44× concurrency @ 262,144 context.
- **gemma-4-E2B-it + assistant MTP (K=2):** health OK, ALU 4/4 ranks, real chat
  requests OK. KV pool 3,215,164 tokens, 24.53× concurrency @ 131,072 context.
- **gemma-4-E4B-it + assistant MTP (K=2):** health OK, ALU 4/4 ranks, real chat
  requests OK. KV pool 2,133,233 tokens, 16.28× concurrency @ 131,072 context.
- **Qwen3.8-27B + built-in MTP (K=2):** health OK, ALU 4/4 ranks.
  Acceptance 80.0% mean (0.92 / 0.68 per position).
  KV pool 882,290 tokens, 3.37× concurrency @ 262,144 context.
- Draft model passed explicitly:
  `--speculative-config '{"method":"mtp","model":"<assistant>","num_speculative_tokens":2}'`.

## Multi-model regression — GPU verified (same hardware)

All four: **health OK, ALU 4/4 ranks, probe returned correct text.**

- qwen3.8-27b (262,144) — Qwen 3.5 hybrid GDN, `--mamba-cache-mode align` + fine-grained prefix cache.
- gemma-4-31b-it (262,144) — head_dim 512 full-attention layers, D512 kernel.
- qwen3.6-35b-a3b (262,144) — Qwen 3.5 MoE hybrid GDN.
- muse-glimmer-30b (131,072) — conditional-generation arch, language-model-only.

## 0.6.0 validation — still applies (kernels unchanged)

- **head_dim 512 forward + decode gates** vs fp64 oracle + D16…D256 regression
  sweep → zero regression on existing dimensions.
- **Gemma-4 31B-it decode: 1.23–1.46× faster than TRITON_ATTN** (gap widens with
  context), exact text parity.
- Build: warning-free wheel (`-Werror`) from a clean source snapshot.
- Host/CPU: unit + contract tests, compiler FP-policy contract (12 runtime
  assertions per host compiler), C++/Python helpers cross-checked against a CPU
  oracle.

## Reproduce

```bash
bash tools/build_rocm_linux.sh
python -m unittest discover -s tests -p 'test_*host.py' -v
bash tools/rebuild_compiler_hardened.sh          # + edge-case & concurrency canaries
python lab/concurrency_canary.py --device 0 --full --report qualification/full.json
```
