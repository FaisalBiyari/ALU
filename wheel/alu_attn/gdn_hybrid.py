# SPDX-License-Identifier: GPL-3.0-only
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project (adapted glue)
# SPDX-FileCopyrightText: Copyright (c) 2023-2025, Songlin Yang, Yu Zhang (FLA)
# The stock GDN prefill stage orchestration has shared source with vLLM's
# vendored flash-linear-attention ops/chunk.py, reviewed at vLLM commit
# 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca. The upstream Apache-2.0 and
# original MIT terms/notices are preserved in LICENSES/ and NOTICE.
# ALU changes the fwd_h stage and the integration/fallback policy.
# alu_attn.gdn_hybrid — rev 0.9.4: from-scratch gfx1030 GDN-chunked-prefill
# fwd_h (the 54% stage) swapped into stock's 6-stage GDN prefill glue, via an
# OOT CustomOp (official extension point, no monkey-patch, no host edits).
#
# Design (hybrid, replace-one-component):
#   stock chunk_gated_delta_rule_fwd =
#     g_cum = chunk_local_cumsum(g)
#     A     = chunk_scaled_dot_kkt_fwd(k, beta, g_cum)
#     A     = solve_tril(A)
#     w,u   = recompute_w_u_fwd(k, v, beta, A, g_cum)
#     h,v_new,final_state = chunk_gated_delta_rule_fwd_h(...)   # <-- 54% stage
#     o     = chunk_fwd_o(q, k, v_new, h, g_cum)
#   The ALU hybrid calls the SAME 5 stock Triton stages (the parts we have NOT
#   yet replaced) and swaps ONLY the fwd_h line for the from-scratch ALU kernel
#   (0.340 ms@1k = 1.74x stock). Stock's fast chunk_fwd_o (0.265 ms@1k) is
#   kept — our ALU fwd_o is still slower and is a separate workstream.
#
# GATE (conservative; any mismatch -> stock path, bit-identical):
#   * single prefill sequence  (cu_seqlens == [0, T], N==1)
#   * fp16, K==V==128, use_qk_l2norm_in_kernel==False (q,k pre-normed upstream)
#   * cuda, contiguous
# Multi-sequence (N>1) prefill falls back to stock (the ALU fwd_h is B=1 for
# now; varlen support is a follow-up).
#
# forward_native runs as an eager island in production mode:3 (ChunkGatedDelta
# Rule.__init__ sets self._forward_method=self.forward_native directly;
# compile_native=False), so the stock Triton stages and the ALU pybind call
# both execute eagerly — no graph-break risk, no opaque-op needed for the
# kernel on the production path.
from __future__ import annotations

import torch
from alu_attn.integration import startup_once, method_compatible, install_oot

__all__ = ["alu_gdn_hybrid", "gate_ok", "AluChunkGatedDeltaRule",
           "register_gdn_oot"]

_FLA = "vllm.third_party.flash_linear_attention.ops"
_ext = None
_logged = {"on": False}


def _get_ext():
    global _ext
    if _ext is None:
        try:
            from alu_attn import gdn_fwd_h_ext as _m  # alu_attn/gdn_fwd_h_ext*.so
            _ext = _m if getattr(_m, "GDN_PREFILL_VALIDATION_ABI", 0) == 1 else None
        except Exception as e:  # noqa: BLE001
            print("[alu-attn] GDN_PREFILL: gdn_fwd_h_ext not importable (%r) "
                  "-> stock GDN prefill path." % (e,), flush=True)
    return _ext


def gate_ok(q, k, v, g, beta, initial_state, cu_seqlens,
            use_qk_l2norm_in_kernel) -> bool:
    """Conservative gate: single-sequence fp16 K=V=128 prefill, l2norm off.
    Any mismatch -> False (stock path). NB: .is_cuda is a *property* in this
    ROCm torch build -> use device.type (build-independent)."""
    from vllm import envs
    if getattr(envs, "VLLM_BATCH_INVARIANT", False):
        return False
    if use_qk_l2norm_in_kernel:
        return False
    if cu_seqlens is None or cu_seqlens.numel() != 2:      # N==1
        return False
    if initial_state is None or initial_state.dim() != 4 \
            or initial_state.shape[0] != 1:
        return False
    for t in (q, k, v):
        if t.dtype != torch.float16 or t.device.type != "cuda":
            return False
    if initial_state.device != q.device or initial_state.dtype != torch.float32:
        return False
    if any(t.device != q.device for t in (k, v, g, beta)):
        return False
    if (q.dim() != 4 or k.dim() != 4 or v.dim() != 4
            or q.shape != k.shape or q.shape[0] != 1 or v.shape[:2] != q.shape[:2]
            or q.shape[1] <= 0 or k.shape[2] <= 0 or v.shape[2] % k.shape[2]
            or initial_state.shape != (1, v.shape[2], 128, 128)
            or k.shape[-1] != 128 or v.shape[-1] != 128):
        return False
    if (cu_seqlens.device != q.device or cu_seqlens.dtype != torch.int32
            or not cu_seqlens.is_contiguous()):
        return False
    # The hybrid path assumes the whole sequence; host offsets must not be
    # read during capture. The stock prefill route handles other layouts.
    with torch.cuda.device(q.device):
        if torch.cuda.is_current_stream_capturing():
            return False
    if cu_seqlens.tolist() != [0, q.shape[1]]:
        return False
    if not (q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
            and initial_state.is_contiguous()):
        return False
    return True


def alu_gdn_hybrid(q, k, v, g, beta, initial_state, output_final_state,
                   cu_seqlens, chunk_indices, chunk_offsets, core_attn_out):
    """The ALU GDN prefill: 5 stock Triton stages + from-scratch ALU fwd_h.
    Returns (o [1,T,Hv,V], final_state [1,Hv,V,K]) — stock shapes."""
    import importlib
    from vllm.third_party.flash_linear_attention.ops.cumsum import chunk_local_cumsum
    from vllm.third_party.flash_linear_attention.ops.chunk_scaled_dot_kkt import (
        chunk_scaled_dot_kkt_fwd)
    from vllm.third_party.flash_linear_attention.ops.solve_tril import solve_tril
    from vllm.third_party.flash_linear_attention.ops.wy_fast import recompute_w_u_fwd
    from vllm.third_party.flash_linear_attention.ops.chunk_o import chunk_fwd_o
    from vllm.third_party.flash_linear_attention.ops.utils import FLA_CHUNK_SIZE

    if not _logged["on"]:
        _logged["on"] = True
        print("[alu-attn] GDN_PREFILL ACTIVE: ALU fwd_h (from-scratch gfx1030) "
              "swapped into GDN chunked-prefill; stock fwd_o + 4 Triton stages "
              "kept. (runtime, eager island — safe in mode:0 and mode:3)",
              flush=True)

    ext = _get_ext()
    assert ext is not None, "gdn_fwd_h_ext missing"
    scale = k.shape[-1] ** -0.5

    # --- the 4 stock pre-fwd_h stages (unchanged, eager) ---
    g_cum = chunk_local_cumsum(g, chunk_size=FLA_CHUNK_SIZE,
                               cu_seqlens=cu_seqlens, chunk_indices=chunk_indices)
    A = chunk_scaled_dot_kkt_fwd(k=k, beta=beta, g=g_cum,
                                 cu_seqlens=cu_seqlens,
                                 chunk_indices=chunk_indices,
                                 output_dtype=torch.float32)
    A = solve_tril(A=A, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices,
                   output_dtype=k.dtype)
    w, u = recompute_w_u_fwd(k=k, v=v, beta=beta, A=A, g_cumsum=g_cum,
                             cu_seqlens=cu_seqlens, chunk_indices=chunk_indices)

    # --- the ALU fwd_h (from-scratch; 3-D, B=1; C-style output buffers) ---
    T = v.shape[1]
    Hv = v.shape[2]
    K = k.shape[-1]
    V = v.shape[-1]
    NT = (T + 63) // 64
    k3 = k[0] if k.dim() == 4 else k
    w3 = w[0] if w.dim() == 4 else w
    u3 = u[0] if u.dim() == 4 else u
    g3 = g_cum.reshape(T, Hv).contiguous()
    h0 = initial_state[0] if initial_state.dim() == 4 else initial_state
    h3 = torch.empty(NT, Hv, V, K, device=k.device, dtype=torch.float16)
    vn3 = torch.empty(T, Hv, V, device=k.device, dtype=torch.float16)
    ht3 = torch.empty(Hv, V, K, device=k.device, dtype=torch.float32)
    ext.gdn_fwd_h(k3.contiguous(), w3.contiguous(), u3.contiguous(), g3,
                  h0.contiguous(), h3, vn3, ht3)

    # --- stock chunk_fwd_o (kept: it is faster than our ALU fwd_o) ---
    o4 = chunk_fwd_o(q=q, k=k, v=(vn3[None] if vn3.dim() == 3 else vn3),
                     h=(h3[None] if h3.dim() == 3 else h3), g=g_cum, scale=scale,
                     cu_seqlens=cu_seqlens, chunk_indices=chunk_indices,
                     core_attn_out=core_attn_out)
    final_state = (ht3[None] if output_final_state else None)
    return o4.to(q.dtype), final_state


class AluChunkGatedDeltaRule:
    """Subclass factory: built lazily so this module imports without vLLM."""
    pass


def _make_alu_class():
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        ChunkGatedDeltaRule)

    class _Alu(ChunkGatedDeltaRule):
        def forward_native(self, q, k, v, g, beta, initial_state,
                           output_final_state, cu_seqlens=None,
                           chunk_indices=None, chunk_offsets=None,
                           use_qk_l2norm_in_kernel=True, core_attn_out=None,
                           aiter_prefill_metadata=None):
            # vLLM 0.32.0 added aiter_prefill_metadata (aiter_flydsl prefill
            # backend; None on 0.31.0 and on the default backend). The ALU
            # kernel does not consume it: delegate to stock when present.
            if aiter_prefill_metadata is not None:
                return super().forward_native(q, k, v, g, beta, initial_state,
                                              output_final_state, cu_seqlens,
                                              chunk_indices, chunk_offsets,
                                              use_qk_l2norm_in_kernel,
                                              core_attn_out,
                                              aiter_prefill_metadata)
            if gate_ok(q, k, v, g, beta, initial_state, cu_seqlens,
                       use_qk_l2norm_in_kernel) and _get_ext() is not None:
                return alu_gdn_hybrid(q, k, v, g, beta, initial_state,
                                      output_final_state, cu_seqlens,
                                      chunk_indices, chunk_offsets,
                                      core_attn_out)
            return super().forward_native(q, k, v, g, beta, initial_state,
                                          output_final_state, cu_seqlens,
                                          chunk_indices, chunk_offsets,
                                          use_qk_l2norm_in_kernel,
                                          core_attn_out,
                                          aiter_prefill_metadata)

    _Alu.__name__ = "AluChunkGatedDeltaRule"
    return _Alu


@startup_once
def register_gdn_oot():
    """Register the OOT GDN class (key = stock class __name__). Never clobbers
    a host-provided OOT of the same name. Returns registered names or []."""
    from vllm.model_executor.custom_op import op_registry_oot
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        ChunkGatedDeltaRule)
    cname = ChunkGatedDeltaRule.__name__
    if cname in op_registry_oot or not method_compatible(ChunkGatedDeltaRule, "forward_native", 14):
        return []
    if _get_ext() is None:
        return []
    # Preflight the private FLA dependencies before any OOT publication.
    import importlib
    for mod, attr in (("cumsum", "chunk_local_cumsum"),
                      ("chunk_scaled_dot_kkt", "chunk_scaled_dot_kkt_fwd"),
                      ("solve_tril", "solve_tril"),
                      ("wy_fast", "recompute_w_u_fwd"), ("chunk_o", "chunk_fwd_o")):
        if not callable(getattr(importlib.import_module(_FLA + "." + mod), attr, None)):
            return []
    if getattr(importlib.import_module(_FLA + ".utils"), "FLA_CHUNK_SIZE", None) != 64:
        return []
    mine = _make_alu_class()
    return [cname] if install_oot(op_registry_oot, cname, mine) else []
