# SPDX-License-Identifier: GPL-3.0-only
# Portions inherited from 2kiss/flash-attention-rdna2 (package/fable_attn/__init__.py).
# Upstream copyright: Copyright 2026 2kiss; Apache-2.0.
# Modified by ALU contributors; ALU distribution under GPL-3.0-only.
# Upstream terms and attribution: see NOTICE and LICENSES/Apache-2.0.txt.
"""alu_attn — drop-in flash-attn implementation for AMD RDNA2/gfx1030 on ROCm.

Exact FlashAttention (forward, backward, and decode) on HIP `v_dot2_f32_f16` kernels with a
flash-attn-compatible entry points. Unsupported combinations are explicitly rejected.
See docs/BUILD.md for the source-build qualification status. For supported configurations:

    import alu_attn; alu_attn.install_as_flash_attn()   # `import flash_attn` now resolves here

or import the API directly:

    from alu_attn import flash_attn_func
"""
import sys
from importlib import import_module
from types import ModuleType
from importlib.machinery import ModuleSpec

from ._version import __version__

__all__ = [
    "flash_attn_func",
    "flash_attn_qkvpacked_func",
    "flash_attn_kvpacked_func",
    "flash_attn_varlen_func",
    "flash_attn_varlen_qkvpacked_func",
    "flash_attn_varlen_kvpacked_func",
    "flash_attn_combine",
    "flash_attn_with_kvcache",
    "bert_padding",
    "paged_attention",
    "create_decode_workspace",
    "DecodeWorkspace",
    "install_as_flash_attn",
    "register_torch_op",
]

# Entry-point discovery must not import torch, vLLM, or native libraries.
_FLASH_EXPORTS = frozenset(name for name in __all__ if name.startswith("flash_attn_"))
_PAGED_EXPORTS = frozenset({"paged_attention", "create_decode_workspace", "DecodeWorkspace"})


def register_torch_op():
    """Explicitly register the optional compatibility operator when needed."""
    return import_module(".torch_op", __name__).register()


def __getattr__(name):
    if name == "_C":
        # PyTorch must be loaded before its linked native extension.
        hardware = import_module(".hardware", __name__)
        hardware.require_gfx1030(*hardware.ENGINE_PARTS)
        return import_module("._C", __name__)
    if name in _FLASH_EXPORTS:
        value = getattr(import_module(".flash_attn_interface", __name__), name)
    elif name in _PAGED_EXPORTS:
        value = getattr(import_module(".paged", __name__), name)
    elif name == "bert_padding":
        value = import_module(".bert_padding", __name__)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))


# Version advertised when this package stands in for flash_attn. This is part of the drop-in API
# contract, not a claim of authorship: downstream libraries feature-gate behavior by version
# (`parse(flash_attn.__version__) >= parse("2.4.2")` is a common check before passing window_size
# or softcap). Advertising only "0.2.0" would make consumers silently disable features that are
# implemented here. The value advertises FA-2-style feature gates, not complete behavioral coverage; the
# local +alu suffix keeps the alternative implementation visible.
FLASH_ATTN_API_VERSION = "2.8.3+alu." + __version__


def install_as_flash_attn(*, replace_existing=False):
    """Register the package under the import names expected by third-party code.

      flash_attn                        — FA-2 argument ordering
      flash_attn.flash_attn_interface   — the same API as a submodule
      flash_attn.bert_padding           — unpad_input/pad_input compatibility
      flash_attn_interface              — FA-3 argument ordering (see fa3_interface)

    FA-2 and FA-3 intentionally remain separate because their positional argument order differs:
    the fourth FA-2 argument is `dropout_p`, while the fourth FA-3 argument is `softmax_scale`.
    Combining them into one function could silently compute the wrong operation.
    """
    # Do not silently replace a host's already imported FA implementation.
    # Replacing modules explicitly is still possible for controlled legacy use.
    existing = [name for name, mod in sys.modules.items()
                if (name == "flash_attn" or name.startswith("flash_attn.") or name == "flash_attn_interface")
                and getattr(mod, "_alu_owner_module", None) is not sys.modules[__name__]
                and not getattr(mod, "__name__", "").startswith("alu_attn.")]
    if existing and not replace_existing:
        raise RuntimeError("flash-attn module already imported; explicit replace_existing=True required")
    from . import flash_attn_interface as _fi
    from . import fa3_interface as _fi3
    from . import bert_padding as _bp
    from . import layers as _layers
    from .layers import rotary as _rotary
    from . import modules as _modules
    from .modules import mha as _mha
    from . import ops as _ops
    from .ops import triton as _triton
    from .ops.triton import layer_norm as _tln
    from .ops import rms_norm as _rms, layer_norm as _ln

    me = sys.modules[__name__]
    # Populate the public API before copying it into the compatibility alias.
    for name in __all__:
        getattr(me, name)
    register_torch_op()
    # Keep ALU distribution identity stable even when advertising FA-2 feature gates.
    # The compatibility package shares callable objects and submodules, not its version.
    alias = sys.modules.get("flash_attn")
    if getattr(alias, "_alu_owner_module", None) is not me:
        alias = ModuleType("flash_attn", me.__doc__)
    alias.__dict__.update({k: v for k, v in vars(me).items()
                           if k not in {"__name__", "__package__", "__spec__", "__loader__", "__version__"}})
    alias.__package__ = "flash_attn"
    alias.__spec__ = ModuleSpec("flash_attn", loader=None, is_package=True)
    alias.__spec__.submodule_search_locations = list(me.__path__)
    alias.__version__ = FLASH_ATTN_API_VERSION
    alias._alu_own_version = __version__
    alias._alu_owner_module = me
    _fi.__version__ = FLASH_ATTN_API_VERSION

    sys.modules["flash_attn"] = alias
    sys.modules["flash_attn.flash_attn_interface"] = _fi
    sys.modules["flash_attn.bert_padding"] = _bp
    # Third-party code imports these submodules directly. They are functional torch
    # implementations, not placeholders, and are required for import-level drop-in compatibility.
    sys.modules["flash_attn.layers"] = _layers
    sys.modules["flash_attn.layers.rotary"] = _rotary
    sys.modules["flash_attn.modules"] = _modules
    sys.modules["flash_attn.modules.mha"] = _mha
    sys.modules["flash_attn.ops"] = _ops
    sys.modules["flash_attn.ops.triton"] = _triton
    sys.modules["flash_attn.ops.triton.layer_norm"] = _tln
    sys.modules["flash_attn.ops.rms_norm"] = _rms
    sys.modules["flash_attn.ops.layer_norm"] = _ln
    sys.modules["flash_attn_interface"] = _fi3
    return alias
