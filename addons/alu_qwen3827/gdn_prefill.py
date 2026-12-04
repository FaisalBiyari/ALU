# SPDX-License-Identifier: GPL-3.0-or-later
# alu_qwen3827.gdn_prefill — GDN chunked-prefill part (vLLM 0.34+): report +
# defer to the base wheel.
#
# On vLLM 0.34 the GDN prefill dispatch is a CustomOp
# (``vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn.
# ChunkGatedDeltaRule``, registered name "chunk_gated_delta_rule"), reachable
# through the official OOT registry (``op_registry_oot``, keyed by the stock
# PYTHON class name).
#
# The GDN prefill ALU implementation lives in the BASE wheel (alu-attn
# 0.9.4+): its GDN_PREFILL part registers an OOT CustomOp swap that grafts the
# gfx1030 ``gdn_fwd_h_ext`` ALU kernel (the ~54%-cost fwd_h stage) into
# stock's chunked-prefill glue. It is model-agnostic (Qwen + Olmo GDN share
# the CustomOp) and multi-sequence prefill falls back to stock (the ALU
# fwd_h is single-sequence).
#
# Precedence (the platform's standing rule): the general (base) wheel owns
# the part; the add-on defers. The add-on's plugin EP runs BEFORE the base's
# GDN prefill registration, so this module NEVER registers a competing OOT —
# even a no-op OOT here would mask the base's kernel-backed OOT (a silent
# perf regression in the standard two-wheel install).
#
# What this part does (loud, never silent):
#   * keeps ALU_DISABLE_GDN_PREFILL / ALU_FORCE_GDN_PREFILL in the add-on
#     capability report (the same gates the base part honors);
#   * prints the one-boot defer report: which wheel owns GDN prefill, what
#     the base OOT does, and when the stock path runs instead (base part
#     off: master/part gate, non-gfx1030 without force, or kernel missing).
#
# The 0.9.8 add-on predated the 0.34 CustomOp and reported "cannot reach the
# free-function GDN prefill dispatch -> stock path" — true on 0.32, wrong on
# 0.34. This module is the truthful 0.34+ replacement for that report.
from __future__ import annotations

import logging
import os

_logger = logging.getLogger("alu_qwen3827.gdn_prefill")


def _base_gdn_prefill_state() -> str:
    """Predict the base wheel's GDN_PREFILL registration outcome.

    Mirrors alu_attn.plugin._register_gdn_prefill's gates (import-level only;
    no vLLM needed). Returns a human string: the state + why.
    """
    if os.environ.get("ALU_DISABLE", "0") not in ("0", ""):
        return "OFF (ALU_DISABLE master gate)"
    if os.environ.get("ALU_DISABLE_GDN_PREFILL", "0") not in ("0", ""):
        return "OFF (ALU_DISABLE_GDN_PREFILL)"
    try:
        import alu_attn  # noqa: F401
    except Exception:  # noqa: BLE001
        return "absent (base alu-attn not installed)"
    gfx1030 = False
    try:
        import torch
        if torch.cuda.is_available():
            gfx1030 = torch.cuda.get_device_capability(0) == (10, 3)
    except Exception:  # noqa: BLE001
        pass
    forced = os.environ.get("ALU_FORCE_GDN_PREFILL", "0") not in ("0", "")
    if not gfx1030 and not forced:
        return "OFF (not gfx1030, ALU_FORCE_GDN_PREFILL not set)"
    if not gfx1030 and forced:
        return "OFF (ALU_FORCE_GDN_PREFILL set but not gfx1030; kernel is " \
               "gfx1030-compiled)"
    try:
        from alu_attn import gdn_fwd_h_ext  # noqa: F401
    except Exception as e:  # noqa: BLE001
        return "OFF (gdn_fwd_h_ext not importable: %r)" % (e,)
    return "ON (OOT CustomOp swap: gdn_fwd_h_ext ALU kernel in stock " \
           "chunked-prefill glue; multi-seq falls back to stock)"


def report_gdn_prefill() -> None:
    """One-boot add-on report for the GDN_PREFILL part (defer-to-base)."""
    from alu_qwen3827.policy import resolve_addon_capability
    cap = resolve_addon_capability()
    part_on = cap["GDN_PREFILL"]["enabled"]
    base_state = _base_gdn_prefill_state()

    if not part_on:
        print("[alu-qwen3827] GDN_PREFILL: OFF (gate) -> stock GDN prefill "
              "path; nothing registered by this add-on.", flush=True)
        return
    if base_state.startswith("ON"):
        print("[alu-qwen3827] GDN_PREFILL: ON — DEFERRED to base alu-attn "
              "(%s). This add-on registers nothing here: the general wheel "
              "precedes (a competing/no-op OOT would mask the base kernel). "
              "The [alu-attn] GDN_PREFILL line in this boot is the final "
              "word." % base_state, flush=True)
        return
    print("[alu-qwen3827] GDN_PREFILL: ON requested, but the base alu-attn "
          "part is %s -> stock GDN prefill path; this add-on owns no GDN "
          "prefill kernel of its own." % base_state, flush=True)
