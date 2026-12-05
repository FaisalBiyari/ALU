# SPDX-License-Identifier: GPL-3.0-only
# alu_qwen3827 — OPTIONAL model add-on for alu-attn.
#
# This package is the out-of-tree "optimized Qwen3.8-27B" add-on. It depends on
# the base `alu-attn` wheel (for the gfx1030 platform/backend/communicator +
# the _C ALU engine kernels). It activates ONLY for the Qwen3_5 / Qwen3.8-27B
# architecture via:
#   - an official `ModelRegistry.register_model` arch anchor (loud guard), and
#   - the stock OOT pluggable-layer registry (GDN decode/prefill + GEMM swaps).
#
# No host vLLM file is ever modified. On a non-gfx1030 box, or with
# ALU_DISABLE / ALU_DISABLE_GDN_* set, every part delegates to the stock
# implementation (bit-identical), so installing this wheel never changes any
# other model's behavior.
from alu_qwen3827.policy import resolve_addon_capability, _logger  # noqa: F401

from ._version import __version__
__all__ = ["__version__"]
