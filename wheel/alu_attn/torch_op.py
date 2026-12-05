# SPDX-License-Identifier: GPL-3.0-only
# Portions inherited from 2kiss/flash-attention-rdna2 (package/fable_attn/torch_op.py).
# Upstream copyright: Copyright 2026 2kiss; Apache-2.0.
# Modified by ALU contributors; ALU distribution under GPL-3.0-only.
# Upstream terms and attribution: see NOTICE and LICENSES/Apache-2.0.txt.
"""Eager-only compatibility operator: preflight misses return an empty tensor.

The sentinel API has data-dependent eligibility and is not a fake-tensor or
compiled-graph API. Native launch failures are never translated into a sentinel.
"""
import math
import torch

from .concurrency import SUPPORTED_HEAD_DIMS
from .hardware import component_status, env_set
from .integration import startup_once, register_tensor_op

LAST_ERROR = None
REGISTERED = False
_LIB = None
_native = None


def _eligible(q, k, v, scale):
    if (q.dim() != 4 or k.dim() != 4 or v.dim() != 4
            or q.device.type != "cuda"
            or q.dtype not in (torch.float16, torch.bfloat16)
            or any(t.device != q.device or t.dtype != q.dtype for t in (k, v))):
        return False
    if q.dtype == torch.bfloat16 and not env_set("ALU_ALLOW_BF16_FP16_ATTENTION"):
        return False
    if (any(not 0 < d <= 536870911 for t in (q, k, v) for d in t.shape)
            or q.shape[-1] not in SUPPORTED_HEAD_DIMS
            or k.shape != v.shape or q.shape[0] != k.shape[0]
            or q.shape[-1] != k.shape[-1] or q.shape[1] % k.shape[1]
            or max(q.shape[:2]) > 65535 or k.shape[1] > 65535):
        return False
    return math.isfinite(scale) and abs(scale) <= 3.4028234663852886e38


def _forward(q, k, v, scale, causal):
    if not _eligible(q, k, v, scale) or _native is None:
        return q.new_empty(0)
    with torch.cuda.device(q.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("ALU compatibility sentinel operator is eager-only")
    qc, kc, vc = (t.contiguous() for t in (q, k, v))
    # Once a launch is attempted, a failure is real, not a route miss.
    out, _ = _native.fwd(qc, kc, vc, float(scale), bool(causal),
                        -1, 0 if causal else -1, 0.0, None, 0.0, 0, 0, None)
    return out


@startup_once
def register():
    global _LIB, REGISTERED, LAST_ERROR, _native
    hardware = component_status("BACKEND")
    if not hardware.eligible:
        LAST_ERROR = hardware.reason
        return False
    try:
        from . import _C
        if (getattr(_C, "ATTENTION_INTEGRATION_ABI", 0) != 1
                or not callable(getattr(_C, "fwd", None))):
            LAST_ERROR = "attention integration ABI missing; rebuild engine"
            return False
        _native = _C
        _LIB = register_tensor_op("alu_attn",
            "forward(Tensor q, Tensor k, Tensor v, float scale, bool causal) -> Tensor",
            _forward)
    except Exception as exc:
        _native = None
        LAST_ERROR = f"{type(exc).__name__}: {exc}"
        return False
    REGISTERED = True
    LAST_ERROR = None
    return True
