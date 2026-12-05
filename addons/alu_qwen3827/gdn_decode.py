# SPDX-License-Identifier: GPL-3.0-only
"""Legacy add-on import path: GDN decode is now owned by the base engine."""
from alu_attn.gdn_decode import install_gdn_decode_hook, engagement_stats

def __getattr__(name):
    if name == "AluQwenGatedDeltaNetAttention":
        from alu_attn import gdn_decode
        if gdn_decode._layer_class is not None:
            return gdn_decode._layer_class
    raise AttributeError(name)
