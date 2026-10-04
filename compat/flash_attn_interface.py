"""flash_attn_interface — top-level FA-3 (Hopper) compatibility module.

FA-3 uses a different positional argument order from FA-2 (the fourth argument is
`softmax_scale`, not `dropout_p`), so the entry points are kept separate: `import flash_attn`
uses FA-2 ordering and `import flash_attn_interface` uses FA-3 ordering. Both call the same kernels.
"""
from alu_attn.fa3_interface import *                 # noqa: F401,F403
from alu_attn.fa3_interface import (                 # noqa: F401
    flash_attn_func, flash_attn_qkvpacked_func, flash_attn_varlen_func,
    flash_attn_with_kvcache, flash_attn_combine, get_scheduler_metadata,
)
