# SPDX-License-Identifier: GPL-3.0-only
# Portions inherited from 2kiss/flash-attention-rdna2 (package/fable_attn/layers/__init__.py).
# Upstream copyright: Copyright 2026 2kiss; Apache-2.0.
# Modified by ALU contributors; ALU distribution under GPL-3.0-only.
# Upstream terms and attribution: see NOTICE and LICENSES/Apache-2.0.txt.
"""flash_attn.layers compatibility modules.

Third-party code imports these directly (for example, `from flash_attn.layers.rotary import
apply_rotary_emb`). The implementations here use pure torch so drop-in compatibility does not
fail at import time.
"""
from . import rotary

__all__ = ["rotary"]
