# alu_attn.w4a16 — W4A16 (GPTQ 4-bit) linear kernel for gfx1030 (ALU 0.10.0).
#
# PROVENANCE: from-scratch ALU implementation. NOT derived from the
# opengfx1030-vllm-rdna fork or from vLLM's stock RDNA W4A16 kernels.
# Wire format: native gptqmodel checkpoint layout (qweight [K/8, N] u32,
# qzeros [G, N/8] u32, scales [G, N] f16); the exllama in-word shuffle is
# applied ONCE in process_weights_after_loading (GPU kernel, verified
# against a Python reference on 2M words).
#
# NUMERICS: exact-integer dequant (1024-offset bit trick: (1024+q) and
# (-(1024+z)) both exact in fp16; their sum == q-z exactly, range
# [-15,15]) with the group scale applied as ONE fp32 FMA per 32-K group.
# No structural error (the fp16-scaled-constants scheme carried ~5%
# per-weight error). GPTQv1 quirk: stored zero = z_true - 1 -> +1 offset
# baked in (ALU_W4A16_ZERO_OFFSET, default 1).
#
# COMPUTE: fp32 accumulation via v_dot2_f32_f16 (fdot2). Decode (M<=32):
# LDS-A / streamed-B split-K kernel, fp32 slab + reduce (never fp16
# atomics). Prefill (M>=33): M_TILE x 1024-tile GEMM, 512-K LDS chunks,
# optional split-K (same slab+reduce).
#
# INTEGRATION: registers AluW4A16LinearKernel (MPLinearKernel subclass) at
# index 0 of the ROCM _POSSIBLE_KERNELS list so it wins selection over
# TritonW4A16 (which on gfx1030 runs at ~9-17% of peak). Gates: master
# ALU_DISABLE, sub ALU_DISABLE_W4A16. Loud, never silent.
from __future__ import annotations

import functools
import os

import torch

_ext = None
_ext_failed = False


_gemm_op_ok = False


def _ensure_gemm_op(ext) -> bool:
    """Register torch.ops.vllm.alu_w4a16_gemm (direct_register_custom_op)
    so torch.compile sees ONE opaque leaf op instead of an untraceable
    pybind call. Must succeed before the kernel is selectable: raw pybind
    in apply_weights aborts dynamo fullgraph capture."""
    global _gemm_op_ok
    if _gemm_op_ok:
        return True
    try:
        from vllm.utils.torch_utils import direct_register_custom_op

        def _impl(x: torch.Tensor, w_q: torch.Tensor,
                  w_zp: torch.Tensor, w_s: torch.Tensor) -> torch.Tensor:
            return ext.gemm(x, w_q, w_zp, w_s)

        def _fake(x: torch.Tensor, w_q: torch.Tensor,
                  w_zp: torch.Tensor, w_s: torch.Tensor) -> torch.Tensor:
            return x.new_empty((x.shape[0], w_q.shape[1]))

        direct_register_custom_op(
            op_name="alu_w4a16_gemm",
            op_func=_impl,
            fake_impl=_fake,
        )
        _gemm_op_ok = True
        print("[alu-attn] w4a16: registered torch op vllm.alu_w4a16_gemm "
              "(unified decode/prefill, graph-safe).", flush=True)
        return True
    except Exception as e:  # noqa: BLE001
        print("[alu-attn] w4a16: torch op registration FAILED (%r) -> "
              "stock W4A16 kernel." % (e,), flush=True)
        return False


def _load_ext():
    """Return the w4a16 extension module (wheel-bundled .so), or None.

    The .so is built as a torch extension named `alu_w4a16_ext`, so its
    PyInit symbol is PyInit_alu_w4a16_ext — it must be loaded through an
    explicit ExtensionFileLoader (a plain `import alu_attn.w4a16_ext`
    would expect PyInit_w4a16_ext)."""
    global _ext, _ext_failed
    if _ext is not None:
        return _ext
    if _ext_failed:
        return None
    try:
        import glob
        import importlib.machinery
        import importlib.util
        here = os.path.dirname(os.path.abspath(__file__))
        cands = sorted(glob.glob(os.path.join(
            here, "w4a16_ext*.so")) + glob.glob(os.path.join(
            here, "alu_w4a16_ext*.so")))
        if not cands:
            raise ImportError("no w4a16_ext*.so in %s" % here)
        path = cands[0]
        loader = importlib.machinery.ExtensionFileLoader("alu_w4a16_ext",
                                                         path)
        spec = importlib.util.spec_from_loader("alu_w4a16_ext", loader)
        mod = importlib.util.module_from_spec(spec)
        loader.exec_module(mod)
        _ext = mod
    except Exception as e:  # noqa: BLE001
        _ext_failed = True
        print("[alu-attn] w4a16: w4a16_ext load failed (%r) -> stock "
              "W4A16 path." % (e,), flush=True)
        return None
    return _ext


def _on_gfx1030() -> bool:
    try:
        from alu_attn.platform import _on_gfx1030 as p
        return p()
    except Exception:  # noqa: BLE001
        import torch
        if not torch.cuda.is_available():
            return False
        try:
            props = torch.cuda.get_device_properties(0)
        except Exception:  # noqa: BLE001
            return False
        return "gfx1030" in (getattr(props, "gcnArchName", "") or "")


def _gfx1030_cached() -> bool:
    # vllm resolves the platform before general_plugins run; cache the
    # answer (torch.cuda init may be expensive at selection time).
    try:
        global _GFX
        return _GFX
    except NameError:
        _GFX = _on_gfx1030()
        return _GFX


class AluW4A16LinearKernel:
    """MPLinearKernel subclass — defined lazily inside install() so the
    vllm imports only happen when the part actually turns ON (keeps the
    plugin import cheap and avoids import-order issues when OFF)."""
    _cls = None

    @classmethod
    def make(cls):
        if cls._cls is not None:
            return cls._cls
        import torch
        from vllm.scalar_type import scalar_types
        from vllm.model_executor.kernels.linear.mixed_precision.MPLinearKernel import (
            MPLinearKernel,
        )
        from vllm.model_executor.parameter import (
            BasevLLMParameter,
            permute_param_layout_,
        )
        from vllm.model_executor.layers.quantization.utils.quant_utils import (
            pack_quantized_values_into_int32,
        )
        from vllm.model_executor.utils import replace_parameter
        from vllm.platforms import current_platform

        DECODE_MAX_M = 32

        class AluW4A16K(MPLinearKernel):
            SUPPORTED_QUANT_TYPES = [scalar_types.uint4b8]

            @classmethod
            def get_min_capability(cls) -> int:
                # ROCm gates via _on_gfx1030 in can_implement.
                return 60

            @classmethod
            def can_implement(cls, c) -> "tuple[bool, str | None]":
                if not current_platform.is_rocm():
                    return False, "ALU W4A16 kernel is ROCm-only"
                if not _gfx1030_cached():
                    return False, "ALU W4A16 kernel requires gfx1030"
                if _load_ext() is None:
                    return False, "ALU W4A16 extension unavailable"
                if c.act_type is not torch.float16:
                    return False, ("ALU W4A16 kernel requires fp16 "
                                   "activations (got %s)" % c.act_type)
                if c.weight_type not in cls.SUPPORTED_QUANT_TYPES:
                    return False, ("quant type %s not supported by ALU "
                                   "W4A16" % c.weight_type)
                if c.group_size != 32:
                    return False, ("ALU W4A16 kernel requires group_size "
                                   "32 (got %d)" % c.group_size)
                K = c.full_weight_shape[0]
                if K % c.group_size != 0:
                    return False, ("K (%d) not divisible by group size "
                                   "(%d)" % (K, c.group_size))
                N = c.partition_weight_shape[1]
                if N % 512 != 0:
                    return False, ("N (%d) not a multiple of the 512/1024 "
                                   "N-tile" % N)
                # Act-ordered (desc_act) GPTQ reorders K per-row; the
                # kernel assumes sequential K (group == 32-K step).
                try:
                    from vllm.config import get_current_vllm_config
                    qc = get_current_vllm_config().quant_config
                    if getattr(qc, "desc_act", False):
                        return False, ("desc_act (act-ordered GPTQ) not "
                                       "supported by ALU W4A16")
                except Exception:  # noqa: BLE001
                    pass  # config not reachable here; assume sequential
                return True, None

            def process_weights_after_loading(self, layer) -> None:
                c = self.config
                device = getattr(layer, self.w_q_name).device

                # Synthesize zero points if the checkpoint lacks them
                # (same GPTQv1 bias-1 quirk as the stock RDNA3 kernel).
                if not c.zero_points:
                    self.w_zp_name = "qzeros"
                    groups = c.partition_weight_shape[0] // c.group_size
                    out_features = c.partition_weight_shape[1]
                    if c.weight_type.has_bias():
                        zeros = torch.full(
                            (groups, out_features),
                            c.weight_type.bias - 1,
                            dtype=torch.int32,
                            device=device,
                        )
                    else:
                        raise NotImplementedError(
                            "ALU W4A16: zero-bias 4-bit quant requires "
                            "explicit zero points (GPTQv1 +1 quirk).")
                    zeros = pack_quantized_values_into_int32(
                        zeros, c.weight_type, packed_dim=1)
                    replace_parameter(layer, self.w_zp_name, zeros)

                def transform_w_q(x):
                    assert isinstance(x, BasevLLMParameter)
                    permute_param_layout_(x, input_dim=0, output_dim=1,
                                          packed_dim=0)
                    x_cont = x.data.contiguous()
                    # In-word exllama shuffle (GPU), ONCE at load: the
                    # kernels read the shuffled word directly.
                    return _load_ext().shuffle(x_cont)

                def transform_w_s(x):
                    assert isinstance(x, BasevLLMParameter)
                    permute_param_layout_(x, input_dim=0, output_dim=1)
                    # scales: [G, N] fp16 — exactly the kernel's native
                    # layout.
                    return x.data.to(dtype=torch.float16).contiguous()

                self._transform_param(layer, self.w_q_name, transform_w_q)
                self._transform_param(layer, self.w_s_name, transform_w_s)
                # qzeros: NO transform — the kernel consumes the checkpoint
                # layout [G, N/8] u32 directly.

            def apply_weights(self, layer, x, bias=None):
                c = self.config
                x_2d = x.reshape(-1, x.shape[-1])
                out_shape = x.shape[:-1] + (c.partition_weight_shape[1],)
                w_q, w_s, w_zp = self._get_weight_params(layer)
                assert w_zp is not None, "ALU W4A16 requires zero points"
                # ONE opaque torch op (decode vs prefill dispatches in C++
                # on M; M is fixed per CUDA-graph capture). Raw pybind
                # calls here would abort torch.compile fullgraph capture.
                out = torch.ops.vllm.alu_w4a16_gemm(x_2d, w_q, w_zp, w_s)
                if bias is not None:
                    out.add_(bias)
                return out.reshape(out_shape)

        cls._cls = AluW4A16K
        return AluW4A16K


def install_w4a16_hook(_env_set, _on_gfx1030) -> bool:
    """Register the kernel at index 0 of the ROCM MP list. Returns True on
    success. Loud on every outcome (wheel convention)."""
    if _env_set("ALU_DISABLE") or _env_set("ALU_DISABLE_W4A16"):
        which = ("/ALU_DISABLE_W4A16" if _env_set("ALU_DISABLE_W4A16")
                 else "")
        print("[alu-attn] W4A16 part OFF (ALU_DISABLE%s) -> stock W4A16 "
              "kernel." % which, flush=True)
        return False
    if not _on_gfx1030():
        print("[alu-attn] W4A16 part OFF (not gfx1030) -> stock W4A16 "
              "kernel.", flush=True)
        return False
    ext = _load_ext()
    if ext is None:
        return False
    if not _ensure_gemm_op(ext):
        return False
    try:
        from vllm.model_executor.kernels.linear import _POSSIBLE_KERNELS
        from vllm.platforms import current_platform
    except Exception as e:  # noqa: BLE001
        print("[alu-attn] W4A16 part: vllm kernel registry unavailable "
              "(%r) -> stock W4A16 kernel." % (e,), flush=True)
        return False
    try:
        kern = AluW4A16LinearKernel.make()
    except Exception as e:  # noqa: BLE001
        print("[alu-attn] W4A16 part: kernel class build failed (%r) -> "
              "stock W4A16 kernel." % (e,), flush=True)
        return False
    lst = _POSSIBLE_KERNELS.get(current_platform._enum)
    if lst is None:
        print("[alu-attn] W4A16 part: no ROCM kernel list for platform %s "
              "-> stock W4A16 kernel." % current_platform._enum, flush=True)
        return False
    if any(k.__name__ == "AluW4A16K" for k in lst):
        print("[alu-attn] W4A16 part: already registered.", flush=True)
        return True
    lst.insert(0, kern)
    print("[alu-attn] W4A16 part ON: AluW4A16K registered at index 0 of "
          "the ROCM MPLinearKernel list (decode M<=%d -> split-K decode "
          "kernel, prefill -> tiled GEMM; fp32-exact dequant, "
          "fdot2 compute)." % 32, flush=True)
    _install_capture_hook(ext)
    return True


def _install_capture_hook(ext) -> None:
    """Brace the vLLM graph-capture window with set_capturing(True/False)
    so the kernel's slab/output buffers take the immortal (hipMalloc)
    path while graphs are being captured (hipStreamIsCapturing
    false-positives on gfx1030 — the process-wide flag is authoritative).
    freeze_capture() finalizes the immortal pool once capture is done."""
    import torch

    def _wrap(fn, name):
        if getattr(fn, "_alu_w4a16_hooked", False):
            return

        @functools.wraps(fn)
        def wrapper(*a, **kw):
            ext.set_capturing(True)
            try:
                return fn(*a, **kw)
            finally:
                ext.set_capturing(False)
                try:
                    ext.freeze_capture()
                except Exception:  # noqa: BLE001
                    pass
                torch.accelerator.synchronize()

        wrapper._alu_w4a16_hooked = True
        return wrapper

    try:
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner
        GPUModelRunner.capture_model = _wrap(
            GPUModelRunner.capture_model, "capture_model")
        print("[alu-attn] W4A16 part: capture-state hook installed on "
              "GPUModelRunner.capture_model (immortal buffers during "
              "graph capture).", flush=True)
    except Exception as e:  # noqa: BLE001
        print("[alu-attn] W4A16 part: capture hook FAILED (%r) — graphs "
              "will capture with non-immortal slab buffers (risk: wrong "
              "replay if the allocator recycles slab memory; watch for "
              "garbage decode after warmup)." % (e,), flush=True)
