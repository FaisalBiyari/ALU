---
tags: [alu]
created: 2026-12-04
---

# PURITY

ALU code is written from scratch specifically for ALU. Rules applied since 2026-12-02:

- No code copied from vLLM, flash-attention, AITER, composable-kernel, or ROCm samples — only their **public interfaces** are re-implemented.
- Compatibility modules (`flash_attn_interface.py`, `bert_padding.py`, `layers/`, `modules/`, `ops/`, `paged.py`) reproduce upstream **behavior and argument order** in original code (pure-torch or ALU-kernel backed). Verified by line-count and content divergence against upstream (e.g. ALU norm wrappers: 20–121 lines vs upstream 473).
- The QuickReduce wrapper (`quickreduce/quick_all_reduce.py`) is a from-scratch reimplementation over the official vLLM backend hook.
- Kernels (`kernels/`, `csrc/`, `src/alu_ar/`, top-level `*.hip`) are original designs. One historical A/B variant implementing an external FA-2 proposal (`fa2_gfx1030.hip`) was explored in 2026 and **is not shipped and not in this tree** — the shipped attention path is `fa_forward_phase80` from `kernels/fa_forward.hip`.
- Verification method per release: string-sweep for attribution markers, upstream-file divergence diff, wheel-members-vs-tree byte check (`scripts/verify_artifact_lineage.py`).

--- Last updated: 2026-12-04
