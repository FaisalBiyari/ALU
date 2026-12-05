# SPDX-License-Identifier: GPL-3.0-only
# alu_qwen3827.model — arch anchor + loud version-drift guard.
#
# Registers the optimized arch for Qwen3.8-27B (config architectures:
# ``Qwen3_5ForConditionalGeneration``) via the official
# ``ModelRegistry.register_model``. The registered class is a THIN subclass of
# the stock model: the heavy lifting (GDN decode/prefill + GEMM) lives in the
# OOT pluggable-layer swaps in gdn_decode.py / gemm.py, which are global. The
# model anchor exists for (a) the arch-specific activation surface and
# (b) the INCOMPATIBILITY GUARD: if the host vLLM's stock model signature has
# drifted so the optimized path can no longer be trusted, the add-on REFUSES
# loudly (prominent error naming the disable vars / wheel bump) rather than
# silently degrading.
from __future__ import annotations

import logging
import os

from alu_qwen3827.policy import resolve_addon_capability, _logger

# The model arch key. Read from config.json in production; this constant is the
# known-good value for Qwen3.8-27B (model_type qwen3_5).
MODEL_ARCH = "Qwen3_5ForConditionalGeneration"


def _import_stock_model():
    """Import the host vLLM's stock Qwen3_5 model class (version-robust)."""
    from vllm.model_executor.models import qwen3_5 as _stock_mod

    return _stock_mod.Qwen3_5ForConditionalGeneration, _stock_mod


def _signature_check(stock_cls, stock_mod) -> list[str]:
    """Detect stock/reference-stack drift that would make the optimized path unsafe.

    Returns a list of human-readable drift reasons (empty = compatible). The
    optimized GDN/GEMM dispatch assumes the stock ``QwenGatedDeltaNetAttention``
    still exposes the same decode/prefill surface the reference 0.11.1 delta targeted.
    """
    reasons: list[str] = []
    try:
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
            QwenGatedDeltaNetAttention as _GDN,
        )
    except Exception as e:  # noqa: BLE001
        reasons.append(
            "cannot import stock QwenGatedDeltaNetAttention: %r "
            "(the GDN layer module moved/renamed in this vLLM version)" % (e,)
        )
        return reasons

    for m in (
        "_forward_core_decode_non_spec",
        "create_qkvz_proj",
        "create_ba_proj",
    ):
        if not hasattr(_GDN, m):
            reasons.append(
                "stock QwenGatedDeltaNetAttention.%s is missing (signature drift)" % m
            )
    return reasons


def build_optimized_model():
    """Return (optimized_cls, drift_reasons). optimized_cls is None when the
    add-on must refuse."""
    cap = resolve_addon_capability()
    if not cap["base_on"]:
        # Master off / non-target GPU: do NOT touch the model at all.
        return None, ["base alu-attn not active (master ALU_DISABLE or non-target GPU)"]

    stock_cls, stock_mod = _import_stock_model()
    drift = _signature_check(stock_cls, stock_mod)
    if drift:
        return None, drift

    class AluQwen3_5ForConditionalGeneration(stock_cls):  # type: ignore[misc, valid-type]
        """Thin optimized Qwen3.8-27B anchor. The GDN decode/prefill + GEMM
        fast-paths are applied by the OOT pluggable-layer registry (see
        gdn_decode.py / gemm.py), not by this class. This class is the arch
        surface + the guard target."""

    AluQwen3_5ForConditionalGeneration.__name__ = "Qwen3_5ForConditionalGeneration"
    return AluQwen3_5ForConditionalGeneration, []


def register_addon_model() -> None:
    """Wire the arch anchor. Loud on refusal; silent-no-op when base is off."""
    cap = resolve_addon_capability()
    if not cap["base_on"]:
        _logger.debug("alu-qwen3827: base off -> not registering model arch")
        return

    opt, drift = build_optimized_model()
    if opt is None:
        # LOUD refuse (mission spec: never silently downgrade).
        msg = (
            "\n=================== alu-qwen3827 REFUSING ====================\n"
            "  The add-on detected an incompatible host vLLM for the optimized\n"
            "  Qwen3.8-27B path and is REFUSING to register it (it will NOT\n"
            "  silently fall back to a degraded/uncertain path).\n"
            "  Reasons:\n"
            + "\n".join("    - %s" % r for r in drift)
            + "\n\n"
            "  To disable the entire integration set ALU_DISABLE=1, or disable\n"
            "  all three add-on parts: ALU_DISABLE_GDN_DECODE=1,\n"
            "  ALU_DISABLE_GDN_PREFILL=1, ALU_DISABLE_GEMM=1.\n"
            "  Or bump the alu-qwen3827 wheel to a build validated against this\n"
            "  host vLLM version.\n"
            "================================================================\n"
        )
        print(msg, flush=True)
        raise RuntimeError("alu-qwen3827: incompatible host vLLM (see report above)")

    from vllm.model_executor.models.registry import ModelRegistry

    ModelRegistry.register_model(MODEL_ARCH, opt)
    _logger.info("alu-qwen3827: registered optimized model for arch %s", MODEL_ARCH)