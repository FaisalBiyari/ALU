# SPDX-License-Identifier: GPL-3.0-only
# Portions inherited from 2kiss/flash-attention-rdna2 (package/fable_attn/modules/__init__.py).
# Upstream copyright: Copyright 2026 2kiss; Apache-2.0.
# Modified by ALU contributors; ALU distribution under GPL-3.0-only.
# Upstream terms and attribution: see NOTICE and LICENSES/Apache-2.0.txt.
"""flash_attn.modules — ready-to-use layers over ALU Attention kernels with upstream-compatible names."""
from . import mha

__all__ = ["mha"]
