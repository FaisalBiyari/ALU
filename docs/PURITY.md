# Source provenance and attribution

This document replaces the previous blanket originality ("PURITY") claim.
ALU began as a derivative of the Apache-2.0 RDNA2 attention implementation
[2kiss/flash-attention-rdna2](https://github.com/2kiss/flash-attention-rdna2).
The original ALU NOTICE at commit
[`6f2e349f0dd5`](https://github.com/FaisalBiyari/ALU/blob/6f2e349f0dd53b9b8d257207747b201e8469ddba/NOTICE)
records that relationship. ALU subsequently added and modified kernels,
dispatch paths, integrations and build tooling. Attribution to upstream does
not diminish the work on those additions.

## Licenses

- The combined ALU distribution is GPL-3.0-only; see [LICENSE](../LICENSE).
- The original upstream license and copyright notice are preserved verbatim in
  [LICENSES/Apache-2.0.txt](../LICENSES/Apache-2.0.txt).
- [NOTICE](../NOTICE) records project attribution. Inherited files identify their
  upstream relationship and applicable license notices.
- Previously granted Apache-2.0 rights are not revoked by subsequent licensing
  changes. External dependencies retain their own licenses.

## Known inherited source map

The following is a conservative, non-exhaustive map. File mappings identify
lineage rather than asserting that every line or later addition is upstream code.

| ALU path | Upstream path |
| --- | --- |
| `kernels/backward.hip`, `fa_common.hpp`, `fa_decode.hip`, `fa_forward.hip` | Corresponding files under `kernels/` |
| `kernels/fa_decode_gate.inc`, `fa_forward_gate.inc` | Corresponding gate files under `kernels/` |
| `kernels/fa_common_hip.hpp` | Generated hipify counterpart of `kernels/fa_common.hpp` |
| `csrc/_bwd_shim.cu`, `_dec_shim.cu`, `_fwd_shim.cu`, `dispatch.cpp`, `fa_iface.h`, `stream.cu` | Corresponding files under `package/csrc/` |
| `wheel/alu_attn/__init__.py`, `bert_padding.py`, `fa3_interface.py`, `flash_attn_interface.py`, `torch_op.py` | Corresponding files under `package/fable_attn/` |
| `wheel/alu_attn/layers/`, `modules/`, `ops/` | Corresponding compatibility modules under `package/fable_attn/` |
| `setup.py` | Historical build layout under `package/setup.py`; substantially changed |

## Pinned vLLM host compatibility source

The optional compatibility builders operate on exact upstream preimages from
[vLLM commit 62d4bc3c7e33](https://github.com/vllm-project/vllm/tree/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca).
The reviewed files carry Apache-2.0 SPDX identifiers and vLLM contributor
copyright notices. The unified-attention file also contains individual author
attribution. Preserve these headers, including individual notices, in patched
files. The ALU patch scripts include source anchor excerpts and insert
identified ALU compatibility changes; they do not establish original authorship
of the surrounding host implementation.

| Upstream file | Pinned Git blob |
| --- | --- |
| `LICENSE` | `261eeb9e9f8b2b4b0d119366dda99c6fd7d35c64` |
| `vllm/v1/attention/ops/triton_unified_attention.py` | `3cb96878b1246bdc94b9d8b2ed79b95804f83f4a` |
| `vllm/model_executor/warmup/kernel_warmup.py` | `bfb04f2c4c2fb82f69e3831665f73c350b1e8313` |
| `vllm/model_executor/determinism/batch_invariant.py` | `0fa3d77c1d44ec0890dc0f588769cc93d80c1489` |

The exact upstream [license](../LICENSES/vLLM-Apache-2.0.txt) is retained
in source staging and required in the ALU engine wheel, alongside NOTICE
and the existing 2kiss license. This is additional attribution, not a claim
that the engine bundles the complete host implementation. Independently
inspect the actual separately built host wheel and its corresponding source,
licenses, notices, build inputs and dependencies before distribution.

## Evidence and limitations

On 2026-12-05, the initial ALU snapshot and current source were compared with
upstream snapshot
[`28ff81534f33`](https://github.com/2kiss/flash-attention-rdna2/tree/28ff81534f33d8ee6a7f8702f079d053130ceef5).
The upstream snapshot is a comparison reference, not a verified original import
commit. The original ALU license text matches that upstream snapshot exactly.

Shared contiguous source sequences remain in attention kernels, the native
dispatcher, and compatibility modules. The historical `fa2_gfx1030.hip` variant
is not present in the current tree, but remains in repository history.
Different line counts, renamed symbols, removal of attribution markers,
and wheel-to-tree comparisons do not establish independent authorship.

Historical descriptions of later code as original or "from scratch" are not
independent provenance evidence. References to collective algorithms, GPTQ
and ExLlama dequantization schemes, GDN/FLA recurrences and GEMM reference
implementations are review leads, not evidence by themselves of copied code
or a license violation. Trace the relevant implementations and source
history before making attribution or originality claims.

This review has not established exhaustive third-party provenance. It has
not cleared every QuickReduce, GEMM, GDN, W4A16 or other later implementation
against all relevant upstream projects. The separate historical-release audit verifies selected asset, archive and
RECORD identities; it does not establish corresponding-source or binary
provenance. No assertion of clean-room
implementation or legal clearance is made.

## Targeted later-kernel comparison (2026-12-13)

A bounded lexical comparison used the actual source contents at ALU
commit `947ba924e90e75c8538bb185de042e622aa6030c` and vLLM commit
`62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`. These are comparison
snapshots, not verified original import revisions. The heuristic removes
whitespace, comments and Python triple-quoted strings, preserves ordinary
identifiers and string tokens, searches contiguous exact 24-token anchors
(with a cap of 64 positions per repeated upstream anchor) and extends each
match. It cannot detect renamed/reordered/adapted code exhaustively.

| Group | ALU source | Upstream comparison | Result |
| --- | --- | --- | --- |
| QuickReduce native | src/alu_ar/alu_ar_gfx1030_v5.cu | csrc/rocm/quickreduce/{quick_reduce_impl.cuh,custom_quickreduce.cu,base.h}; csrc/custom_all_reduce.cuh | 4 pairs, longest detected 29 tokens |
| QuickReduce Python | wheel/alu_attn/quickreduce/quick_all_reduce.py | vllm/distributed/device_communicators/quick_all_reduce.py | 1 pair, no detected 24-token anchor |
| GEMM/W4A16 | alu_w4a16.hip, alu_gemv.hip, alu_skinny_v2_hip.hip, alu_skinny_smallm.hip | csrc/quantization/gptq/{q_gemm.cu,qdq_4.cuh}; csrc/rocm/{q_gemm_rdna3.cu,skinny_gemms.cuh,skinny_gemms_int4.cuh} | 20 pairs, no detected 24-token anchor |
| GDN native | alu_gdn_decode.hip, kernels/gdn_decode.hip, kernels/gdn_decode_v4.hip, gdn_fwd_h_hip.hip | csrc/gdn/fused_gdn_decode_kernel.cu | 4 pairs, no detected 24-token anchor |
| GDN Python | wheel/alu_attn/{gdn_hybrid.py,gdn_decode.py} | vllm/third_party/flash_linear_attention/ops/{chunk.py,chunk_delta_h.py,fused_recurrent.py} | 6 pairs, longest detected 47 tokens |

The GDN result is a shared stock-stage call sequence spanning
chunk_scaled_dot_kkt_fwd, solve_tril and recompute_w_u_fwd in
gdn_hybrid.py (reviewed ALU blob `c85be89392dcba58c4276f1df9bdee6b62857811`)
and vendored ops/chunk.py (upstream blob
`caf8b0c976546141be9bdb35c1d36716daf3c176`).
The surrounding ALU comments already identify the retained stock glue.
The reference has an Apache-2.0 header, vLLM attribution and an original
MIT notice for Songlin Yang and Yu Zhang. Preserve conservative attribution
in the ALU file and NOTICE, and retain the exact vendored FLA LICENSE
(blob `559c4d95cdff5c448233984c1a43417b77cd97d6`) as
[flash-linear-attention-MIT.txt](../LICENSES/flash-linear-attention-MIT.txt).
Source staging, packaging and the wheel verifier require this license.
The attribution update changes no executed GDN code.

The 35 pairings are a targeted review, not exhaustive provenance
clearance. Short shared sequences may be interface or common idiom;
lack of a long exact match does not establish independent authorship.
Historical upstream versions, reference stacks, ExLlama/GPTQ, independent
FLA snapshots and further implementation families remain review leads.
A complete provenance and corresponding-source review is still mandatory.

## Release requirements

Before public distribution:

- Preserve relevant upstream copyright, patent, trademark and attribution
  notices and identify changes to inherited source.
- Review later additions and build inputs for further inherited code; record
  the source revision and applicable terms for each identified dependency.
- Include LICENSE, NOTICE and the upstream license in rebuilt distributions
  that contain inherited material. Inspect wheel/ZIP contents, not just the
  source repository.
- Confirm the corresponding source and build instructions for distributed
  binaries and any applicable GPLv3 source obligations.
- Review historical tags and downloadable artifacts separately. Do not
  silently replace artifacts under the same version.

`scripts/verify_artifact_lineage.py` checks selected wheel consistency
properties; it is not an authorship, copyright, or legal compliance test.

## Recovered legacy GDN source

The subsequent numerical-correctness repair adds validation to the recovered extension wrapper; the recovery hashes below describe the original recovery, not the modified wrapper.

The source-build repair originally restored `alu_gdn_decode.hip` and
`alu_gdn_decode_ext.hip` byte-for-byte from ALU commit
`8d32828cb95e2aed574419da7bb609d26d9997bd`. Their Git blob IDs are
`5f72a773379b08663058fc962b9989566a85a09d` and
`2717b2aa785a60c26dd08706895dcca7d7ac206b`, respectively. This records
historical provenance, not verified original authorship or equivalence to the
shipped binary. The later-implementation licensing and correctness review
remains outstanding.
