"""flash_attn — exact FlashAttention for gfx1030 (RX 6800 XT).

This module intentionally uses the same import name as the upstream project so existing code works without
modification: `import flash_attn` resolves to these kernels. The implementation itself lives in
the `alu_attn` package (kernels, gates, PLAN.md); this compatibility package only exposes the
public names in the upstream layout.
"""
from alu_attn import FLASH_ATTN_API_VERSION as __version__   # noqa: F401
from alu_attn.flash_attn_interface import (
    flash_attn_func,
    flash_attn_qkvpacked_func,
    flash_attn_kvpacked_func,
    flash_attn_varlen_func,
    flash_attn_varlen_qkvpacked_func,
    flash_attn_varlen_kvpacked_func,
    flash_attn_combine,
    flash_attn_with_kvcache,
)
from . import bert_padding, flash_attn_interface, layers, modules, ops

__all__ = [
    "flash_attn_func", "flash_attn_qkvpacked_func", "flash_attn_kvpacked_func",
    "flash_attn_varlen_func", "flash_attn_varlen_qkvpacked_func",
    "flash_attn_varlen_kvpacked_func", "flash_attn_combine", "flash_attn_with_kvcache",
    "bert_padding", "flash_attn_interface", "layers", "modules", "ops",
]
