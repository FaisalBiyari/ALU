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
# No host vLLM file is modified. Unsupported or unknown GPU architectures
# cannot activate this add-on; ALU_DISABLE and part disables are respected.
# Some OOT swaps are global; runtime equivalence remains a qualification gate.
from alu_qwen3827.policy import resolve_addon_capability, _logger  # noqa: F401

from ._version import __version__
__all__ = ["__version__"]
