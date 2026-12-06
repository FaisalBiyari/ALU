# SPDX-License-Identifier: GPL-3.0-only
"""Independent CPU arithmetic for Correction 16; no ALU or GPU backend imports."""
import math
import torch


def cpu64(tensor):
    return tensor.detach().to(device="cpu", dtype=torch.float64)


def attention(q, k, v, *, scale, causal=False, window=(-1, -1), softcap=0.0):
    """BHSD reference, bottom-right alignment, grouped query heads.

    Inputs must already be CPU double tensors, which allows CPU autograd
    for gradient checks. Completely masked rows yield zero and -inf LSE.
    """
    ratio = q.shape[1] // k.shape[1]
    k = k.repeat_interleave(ratio, dim=1)
    v = v.repeat_interleave(ratio, dim=1)
    scores = (q @ k.transpose(-1, -2)) * scale
    if softcap:
        scores = torch.tanh(scores / softcap) * softcap
    sq, sk = q.shape[-2], k.shape[-2]
    pos = torch.arange(sq)[:, None] + sk - sq
    keys = torch.arange(sk)[None, :]
    visible = torch.ones((sq, sk), dtype=torch.bool)
    left, right = window
    if causal:
        right = 0
    if left >= 0:
        visible &= keys >= pos - left
    if right >= 0:
        visible &= keys <= pos + right
    scores = scores.masked_fill(~visible, -torch.inf)
    lse = torch.logsumexp(scores, dim=-1)
    # Avoid NaN softmax and invalid gradients on fully masked rows.
    safe = torch.where(visible.any(-1)[:, None], scores, torch.zeros_like(scores))
    probabilities = safe.softmax(dim=-1).masked_fill(~visible, 0)
    return probabilities @ v, lse


def gdn_step(mixed, a, b, a_log, dt_bias, state, slots, scale):
    """CPU float64 mathematical recurrence; state layout [slots,HV,V,K]."""
    mixed, a, b, a_log, dt_bias, state = map(cpu64, (mixed, a, b, a_log, dt_bias, state))
    state = state.clone()
    hv, vdim, kdim = state.shape[1:]
    heads = (mixed.shape[1] - hv * vdim) // (2 * kdim)
    q, k, v = mixed.split((heads * kdim, heads * kdim, hv * vdim), dim=-1)
    q = q.reshape(-1, heads, kdim).repeat_interleave(hv // heads, dim=1)
    k = k.reshape(-1, heads, kdim).repeat_interleave(hv // heads, dim=1)
    v = v.reshape(-1, hv, vdim)
    q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6) * scale
    k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    decay = torch.exp(-a_log.exp() * torch.nn.functional.softplus(a + dt_bias))
    beta = b.sigmoid()
    out = torch.zeros((mixed.shape[0], 1, hv, vdim), dtype=torch.float64)
    for i, slot in enumerate(slots.tolist()):
        if slot <= 0:
            continue
        old = state[slot] * decay[i, :, None, None]
        delta = (v[i] - (old @ k[i, :, :, None]).squeeze(-1)) * beta[i, :, None]
        updated = old + delta[:, :, None] * k[i, :, None, :]
        state[slot] = updated
        out[i, 0] = (updated @ q[i, :, :, None]).squeeze(-1)
    return out, state


def chunk_h(k, w, u, g, h0, *, block=64):
    """Reference for the chunk_h primitive, not full GDN prefill.

    The contract rounds the chunk-state matrix and gated v to FP16 for
    dot products, retaining the recurrent state in FP32. Math is otherwise
    performed in CPU float64. g is chunk-local cumulative natural-log decay.
    """
    k, w, u, g = map(cpu64, (k, w, u, g))
    b, t, hk, kd = k.shape
    hv, vd = u.shape[-2:]
    state = cpu64(h0).clone() if h0 is not None else torch.zeros(
        (b, hv, vd, kd), dtype=torch.float64)
    k = k.repeat_interleave(hv // hk, dim=2)
    chunks, values = [], []
    for start in range(0, t, block):
        end = min(start + block, t)
        half_state = state.half().double()
        chunks.append(half_state)
        wc = w[:, start:end].transpose(1, 2)
        kc = k[:, start:end].transpose(1, 2)
        uc = u[:, start:end].transpose(1, 2)
        gc = g[:, start:end].transpose(1, 2)
        residual = uc - wc @ half_state.transpose(-1, -2)
        values.append(residual.half().double().transpose(1, 2))
        last = gc[..., -1:]
        gated = (residual * (last - gc).exp()[..., None]).half().double()
        state = state * last.exp()[..., None] + gated.transpose(-1, -2) @ kc
        state = state.float().double()
    return torch.stack(chunks, dim=1), torch.cat(values, dim=1), state


def pack_nibbles(codes, axis):
    """Raw little-nibble order, signed int32 storage of unsigned bit patterns."""
    rows = codes.to(device="cpu", dtype=torch.int64).movedim(axis, -1)
    if rows.shape[-1] % 8 or not ((rows >= 0) & (rows <= 15)).all():
        raise ValueError("nibble codes must be 0..15 and packed axis divisible by eight")
    groups = rows.reshape(*rows.shape[:-1], -1, 8)
    shifts = torch.arange(8, dtype=torch.int64) * 4
    packed = (groups << shifts).sum(dim=-1).to(torch.int32)
    return packed.movedim(-1, axis).contiguous()


def dequantize(codes, zeros, scales, offset):
    """Unpacked GPTQ reference: effective zero = stored zero + offset."""
    if offset not in (0, 1):
        raise ValueError("offset must be 0 or 1")
    return (cpu64(codes) - (cpu64(zeros) + offset).repeat_interleave(32, dim=0)) * \
        cpu64(scales).repeat_interleave(32, dim=0)


def compare(actual, expected, *, atol, rtol, dtype=None):
    """Return evidence before any failure decision. Never accept NaN/Inf."""
    a, b = cpu64(actual), cpu64(expected)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {tuple(a.shape)} vs {tuple(b.shape)}")
    if not a.numel() or not math.isfinite(atol) or not math.isfinite(rtol) or atol < 0 or rtol < 0:
        raise ValueError("invalid comparison")
    good_a, good_b = torch.isfinite(a), torch.isfinite(b)
    finite = good_a & good_b
    delta = (a[finite] - b[finite]).abs()
    absmax = delta.max().item() if delta.numel() else None
    relmax = (delta / b[finite].abs().clamp_min(1e-12)).max().item() if delta.numel() else None
    bad = int((delta > atol + rtol * b[finite].abs()).sum())
    na, nb = int((~good_a).sum()), int((~good_b).sum())
    dtype_ok = dtype is None or actual.dtype == dtype
    return {"shape": list(a.shape), "dtype": str(actual.dtype), "expected_dtype": str(dtype) if dtype else None,
            "atol": atol, "rtol": rtol, "max_abs": absmax, "max_rel_floor_1e-12": relmax,
            "actual_nonfinite": na, "reference_nonfinite": nb, "outside_tolerance": bad,
            "passed": bool(dtype_ok and not na and not nb and not bad)}
