# SPDX-License-Identifier: GPL-3.0-only
"""Startup-only safety boundary for the host custom all-reduce (C16-F05).

The initial vLLM platform capability query precedes model configuration.
Only the finalized config and a unanimous worker-group vote authorize the
host custom collective. ALU QuickReduce has its own independent policy.
"""
from alu_attn.hardware import disabled_by
from alu_attn.quickreduce.protocol import phase, CollectiveFailure


def bf16_model(config):
    """Check the resolved host model dtype without importing torch/vLLM."""
    dtype = getattr(getattr(config, "model_config", None), "dtype", None)
    return str(dtype) in ("torch.bfloat16", "bfloat16")


def custom_ar_blocker(config, *, enabled, batch_invariant=False):
    """Return a reason to disable, or None for an explicitly eager host.

    Do not enable host custom AR for graph-capable/unknown configurations,
    even with ALU_FORCE, ALU_FORCE_CUSTOM_AR or QR graph opt-in. An explicit
    host disable is authoritative and is never reset here.
    """
    blocker = disabled_by("CUSTOM_AR")
    if blocker:
        return f"disabled ({blocker})"
    if not enabled:
        return "ALU custom AR not eligible"
    if batch_invariant:
        return "host batch invariance requested"
    if bf16_model(config):
        return "BF16 host custom AR not qualified on gfx1030; use ordinary host collective"
    parallel = getattr(config, "parallel_config", None)
    if getattr(parallel, "disable_custom_all_reduce", None) is not False:
        return "host custom AR disabled or unknown"
    model = getattr(config, "model_config", None)
    compilation = getattr(config, "compilation_config", None)
    mode = getattr(compilation, "cudagraph_mode", None)
    if (getattr(model, "enforce_eager", None) is not True
            or getattr(mode, "name", None) != "NONE"
            or getattr(compilation, "cudagraph_mm_encoder", False)):
        return "C16-F05: graph-capable/unknown configuration; host custom AR requires explicit eager mode"
    return None


def enforce_config(config, *, enabled, batch_invariant=False):
    """Apply the final decision before the host constructs any communicator."""
    parallel = getattr(config, "parallel_config", None)
    if parallel is None or not hasattr(parallel, "disable_custom_all_reduce"):
        raise RuntimeError("ALU custom AR: unsupported host parallel config")
    reason = custom_ar_blocker(config, enabled=enabled, batch_invariant=batch_invariant)
    if reason is not None:
        parallel.disable_custom_all_reduce = True
    return reason


def agree_custom_ar(gather, world, local):
    """All TP ranks decide before host IPC/resources are initialized.

    A negative local vote means all ranks use host fallback. Failed or
    malformed agreement is fatal, never a rank-local retry/fallback.
    """
    votes = phase(gather, world, "host custom AR startup policy", local)
    if any(type(vote) is not bool for vote in votes):
        raise CollectiveFailure("invalid host custom AR policy vote; restart worker group")
    return all(votes)
