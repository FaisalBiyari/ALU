# SPDX-License-Identifier: GPL-3.0-only
"""Small precision contracts shared by ALU's Python dispatch paths."""
import math

import torch


def w4a16_zero_offset(convention, raw_offset=None):
    """Host codes already equal z; legacy/raw codes use an explicit offset."""
    if convention == "host":
        return 0
    if convention != "legacy":
        raise ValueError("ALU_W4A16_ZERO_CONVENTION must be host or legacy")
    if raw_offset in (None, ""):
        return 1
    if raw_offset not in ("0", "1"):
        raise ValueError("ALU_W4A16_ZERO_OFFSET must be 0 or 1")
    return int(raw_offset)


def packed_symmetric_zero(offset):
    """Signed int32 containing eight identical nibbles for exact z=8."""
    if offset not in (0, 1):
        raise ValueError("W4A16 zero offset must be 0 or 1")
    word = (8 - offset) * 0x11111111
    return word - (1 << 32) if word >= (1 << 31) else word


def fp16_logits_allowed(head_dtype, allow_lossy=False):
    """FP16-written logits cannot be reconstructed as full-precision logits."""
    return head_dtype == torch.float16 or (allow_lossy and head_dtype == torch.float32)


def relative_max_error(actual, reference):
    """A nonfinite value or wrong shape must fail a numerical self-test."""
    if actual.shape != reference.shape or actual.numel() == 0:
        return math.inf
    error = (actual.float() - reference.float()).abs().max().item()
    magnitude = reference.float().abs().max().item()
    if not math.isfinite(error) or not math.isfinite(magnitude):
        return math.inf
    if magnitude == 0:
        return 0.0 if error == 0 else math.inf
    return error / magnitude


def gdn_decode_reason(mixed, a, b, A_log, dt_bias, state, indices, out, *, legacy=False):
    """Check metadata before a state-mutating convolution or GDN kernel.

    No tensor-value reads or device synchronization. v2/v4 accept FP32 state
    and FP16 or FP32 decay vectors; the separate historical fused extension
    accepts FP16 state and FP16 decay vectors only. Index values are supplied
    by the host scheduler; validating their contents is a separate concern.
    """
    values = (mixed, a, b, A_log, dt_bias, state, indices, out)
    if any(t is None for t in values):
        return "missing GDN input"
    if mixed.device.type != "cuda" or any(t.device != mixed.device for t in values):
        return "GDN tensors must share one GPU"
    if any(t.dtype != torch.float16 for t in (mixed, a, b, out)):
        return "GDN activations and output must be FP16"
    decay_dtypes = (torch.float16,) if legacy else (torch.float16, torch.float32)
    if A_log.dtype not in decay_dtypes or dt_bias.dtype not in decay_dtypes:
        return "unsupported GDN decay parameter dtype"
    if state.dtype != (torch.float16 if legacy else torch.float32):
        return "legacy GDN state must be FP16" if legacy else "GDN v2/v4 state must be FP32"
    if indices.dtype != torch.int32 or not indices.is_contiguous():
        return "GDN indices must be contiguous int32"
    if mixed.dim() != 2 or out.dim() != 4 or state.dim() != 4:
        return "unsupported GDN tensor ranks"
    batch, packed = mixed.shape
    hv = out.shape[2]
    if batch <= 0 or hv <= 0 or tuple(out.shape) != (batch, 1, hv, 128):
        return "unsupported GDN output shape"
    if state.shape[0] <= 0 or tuple(state.shape[1:]) != (hv, 128, 128):
        return "unsupported GDN recurrent-state shape"
    qk = packed - hv * 128
    if qk <= 0 or qk % 256 or hv % (qk // 256):
        return "unsupported GDN packed head layout"
    if tuple(a.shape) != (batch, hv) or tuple(b.shape) != (batch, hv):
        return "unsupported GDN gate shape"
    if tuple(A_log.shape) != (hv,) or tuple(dt_bias.shape) != (hv,) or tuple(indices.shape) != (batch,):
        return "unsupported GDN decay/index shape"
    if not A_log.is_contiguous() or not dt_bias.is_contiguous():
        return "GDN decay vectors must be contiguous"
    if any(t.stride(-1) != 1 for t in (mixed, a, b, out, state)):
        return "GDN innermost dimension must be contiguous"
    if (state.stride(1) != 128 * 128 or state.stride(2) != 128
            or state.stride(0) < hv * 128 * 128
            or out.stride(2) != 128 or out.stride(0) < hv * 128
            or mixed.stride(0) < packed or a.stride(0) < hv or b.stride(0) < hv):
        return "unsupported GDN tensor strides"
    if legacy and not all(t.is_contiguous() for t in values):
        return "legacy GDN requires contiguous recurrence inputs"
    return None


def legacy_conv_reason(mixed, state, conv_state, conv_weight, conv_bias):
    """Metadata guard for the historical width-four FP16 fused extension."""
    dim = mixed.shape[1]
    if any(t.device != mixed.device or t.dtype != torch.float16
           for t in (conv_state, conv_weight)):
        return "legacy GDN convolution requires FP16 on the same GPU"
    if tuple(conv_state.shape) != (state.shape[0], dim, 3):
        return "legacy GDN convolution-state shape mismatch"
    if tuple(conv_weight.shape) != (dim, 4) or not conv_weight.is_contiguous():
        return "legacy GDN convolution weight must be contiguous [D,4]"
    if conv_bias is not None and (conv_bias.device != mixed.device or conv_bias.dtype != torch.float16
                                 or tuple(conv_bias.shape) != (dim,) or not conv_bias.is_contiguous()):
        return "legacy GDN convolution bias mismatch"
    return None
