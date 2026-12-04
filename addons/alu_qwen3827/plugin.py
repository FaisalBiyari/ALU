# SPDX-License-Identifier: GPL-3.0-or-later
# alu_qwen3827.plugin — the vllm.general_plugins entry point for the add-on.
#
# Called by vLLM at startup AFTER the platform is resolved. For each add-on
# part that is ON (per policy), it registers the corresponding OOT pluggable
# layer(s) exactly once, prints the one-boot capability report, registers the
# optimized model arch (with the loud incompatibility guard), and is otherwise a
# silent no-op. It NEVER modifies any host vLLM file and NEVER removes a
# host-provided OOT entry of the same class name.
from __future__ import annotations

import logging

_logger = logging.getLogger("alu_qwen3827.plugin")

_GEMM_LINEARS = ("MergedColumnParallelLinear", "QKVParallelLinear", "RowParallelLinear", "ReplicatedLinear")


def _register_gdn_decode() -> None:
    from vllm.model_executor.custom_op import op_registry_oot
    from alu_qwen3827.gdn_decode import AluQwenGatedDeltaNetAttention

    name = "QwenGatedDeltaNetAttention"
    if name in op_registry_oot:
        return  # a host-provided OOT of the same name wins (never clobber)
    AluQwenGatedDeltaNetAttention.name = name
    op_registry_oot[name] = AluQwenGatedDeltaNetAttention


def _register_gemm() -> None:
    from vllm.model_executor.custom_op import op_registry_oot
    from alu_qwen3827.gemm import make_oot_linear
    from vllm.model_executor.layers import linear as _lin

    for cname in _GEMM_LINEARS:
        cls = getattr(_lin, cname, None)
        if cls is None or cname in op_registry_oot:
            continue
        try:
            oot = make_oot_linear(cls)
            oot.name = cname
            op_registry_oot[cname] = oot
        except Exception as e:  # noqa: BLE001 - loud, keep the others active
            _logger.error("alu-qwen3827: GEMM OOT swap failed for %s: %r", cname, e)


def _register_gdn_prefill() -> bool:
    """GDN_PREFILL part (vLLM 0.34+): report the defer-to-base decision.

    Returns True iff the part is ON (reported). The base alu-attn wheel owns
    the GDN prefill ALU implementation (OOT CustomOp swap with the
    gdn_fwd_h_ext kernel, 0.9.4+); the general wheel precedes, so the add-on
    registers nothing here (see gdn_prefill.py for the full reasoning).
    """
    from alu_qwen3827.gdn_prefill import report_gdn_prefill
    report_gdn_prefill()
    from alu_qwen3827.policy import resolve_addon_capability
    return resolve_addon_capability()["GDN_PREFILL"]["enabled"]


def register_addon_plugins() -> None:
    """The general_plugins entry point (no-arg callable)."""
    try:
        from alu_qwen3827.policy import resolve_addon_capability, report_addon_capability
    except Exception as e:  # noqa: BLE001
        print("[alu-qwen3827] add-on failed to load (base alu-attn missing?): %r" % (e,), flush=True)
        return

    cap = resolve_addon_capability()
    report_addon_capability()

    if not cap["base_on"]:
        print("[alu-qwen3827] base alu-attn not active -> add-on parts OFF "
              "(stock behavior preserved; nothing registered).", flush=True)
        return

    registered = []

    if cap["GDN_DECODE"]["enabled"]:
        try:
            _register_gdn_decode()
            registered.append("GDN_DECODE")
        except Exception as e:  # noqa: BLE001
            print("[alu-qwen3827] GDN_DECODE register FAILED: %r (part off, rest continue)" % (e,), flush=True)

    if cap["GEMM"]["enabled"]:
        try:
            _register_gemm()
            registered.append("GEMM")
        except Exception as e:  # noqa: BLE001
            print("[alu-qwen3827] GEMM register FAILED: %r (part off, rest continue)" % (e,), flush=True)
        try:
            from alu_qwen3827.logits import register_logits_processor
            register_logits_processor()   # lm_head ALU dispatch rides the GEMM part
            registered.append("LOGITS(GEMM)")
        except Exception as e:  # noqa: BLE001
            print("[alu-qwen3827] LOGITS register FAILED: %r (head stays stock)" % (e,), flush=True)

    if cap["GDN_PREFILL"]["enabled"]:
        try:
            if _register_gdn_prefill():
                registered.append("GDN_PREFILL(defer-to-base)")
            # The report inside _register_gdn_prefill already said exactly
            # why (gate state / base state) -> loud, never silent.
        except Exception as e:  # noqa: BLE001
            print("[alu-qwen3827] GDN_PREFILL report FAILED: %r "
                  "(stock path, base wheel unaffected)" % (e,), flush=True)

    # Model arch anchor + loud incompatibility guard (raises on refusal).
    try:
        from alu_qwen3827.model import register_addon_model
        register_addon_model()
        registered.append("MODEL")
    except RuntimeError:
        raise  # the prominent refusal report (by design)
    except Exception as e:  # noqa: BLE001
        print("[alu-qwen3827] MODEL anchor register FAILED: %r" % (e,), flush=True)

    print("[alu-qwen3827] add-on ACTIVE. registered: %s" % (registered or "(none)"), flush=True)


# Alias so the EP can point at either name.
register_plugins = register_addon_plugins
