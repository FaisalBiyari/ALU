"""flash_attn.flash_attn_interface — FA-2 argument ordering, matching upstream."""
from alu_attn.flash_attn_interface import *          # noqa: F401,F403
from alu_attn.flash_attn_interface import (          # noqa: F401
    flash_attn_func, flash_attn_qkvpacked_func, flash_attn_kvpacked_func,
    flash_attn_varlen_func, flash_attn_varlen_qkvpacked_func,
    flash_attn_varlen_kvpacked_func, flash_attn_combine, flash_attn_with_kvcache,
)
from alu_attn import FLASH_ATTN_API_VERSION as __version__   # noqa: F401
