# SPDX-License-Identifier: GPL-3.0-only
# Portions inherited from 2kiss/flash-attention-rdna2 (package/fable_attn/ops/__init__.py).
# Upstream copyright: Copyright 2026 2kiss; Apache-2.0.
# Modified by ALU contributors; ALU distribution under GPL-3.0-only.
# Upstream terms and attribution: see NOTICE and LICENSES/Apache-2.0.txt.
"""Name-compatible `flash_attn.ops` implemented in pure torch without Triton.

Triton is not available for ROCm gfx1030 in this project, so these functions use ordinary torch
operations. Numerical behavior is preserved, but kernel fusion is not. The modules exist so
third-party code does not fail at import time.
"""
from . import triton
from .rms_norm import RMSNorm, rms_norm, dropout_add_rms_norm
from .layer_norm import LayerNorm, dropout_add_layer_norm

__all__ = ["triton", "RMSNorm", "rms_norm", "dropout_add_rms_norm",
           "LayerNorm", "dropout_add_layer_norm"]
