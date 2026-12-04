# SPDX-License-Identifier: GPL-3.0-or-later
"""alu_attn.communicator — ALU wheel all-reduce communicator (out-of-tree).

Out-of-tree device communicator returned by ``ALUPlatform.get_device_communicator_cls``.
It subclasses the host vLLM ``CudaCommunicator`` (so every stock AR backend is
inherited untouched) and adds ONE thing: the gfx1030 QuickReduce path using the
bundled ``qr_gfx1030_vllmXXX.so``.

The gfx1030 QuickReduce logic (external-.so loader, arch gate, measured TP4
size router QUICK<=327680B / RCCL above, dispatch) is the verified reference stack
implementation — see ``alu_attn/quickreduce/quick_all_reduce.py`` (a
parameter-driven copy; the wheel never reads VLLM_ROCM_GFX1030_* env vars,
activation is passed in from ``resolve_capability()``).

Official extension point: ``Platform.get_device_communicator_cls``
(``vllm/platforms/rocm.py``), consumed by ``vllm/distributed/parallel_state.py``
via ``resolve_obj_by_qualname`` + the same ctor args. No monkey-patching.
"""
from __future__ import annotations

import torch

from vllm.distributed.device_communicators.cuda_communicator import (
    CudaCommunicator as _HostCudaCommunicator,
)
from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
from vllm.logger import init_logger

from alu_attn.platform import resolve_capability
from alu_attn.quickreduce.quick_all_reduce import QuickAllReduce as _AluQuickAllReduce

logger = init_logger(__name__)

# Measured TP4 FP16 router boundary on the gfx1030 XGMI clique (reference-stack-verified):
# QUICK <= 327680 bytes; RCCL above the boundary.
_QR_BOUNDARY_BYTES = 327680


class AluCommunicator(_HostCudaCommunicator):
    """Host CudaCommunicator + gfx1030 QuickReduce (bundled .so).

    The stock CudaCommunicator builds a stock QuickAllReduce that is DISABLED
    on gfx1030 (stock only enables gfx94/gfx95). After super().__init__ we swap
    self.qr_comm for the wheel's gfx1030-capable QuickAllReduce. all_reduce
    gains the measured size router (QUICK below the boundary, RCCL above) so
    every TP collectve rides the fastest verified path.
    """

    def __init__(self, *args, **kwargs):
        cap = resolve_capability()
        self._alu_force_qr = bool(cap["QUICK_REDUCE"]["enabled"])
        self._alu_qr_so: str | None = None
        if self._alu_force_qr:
            # Reason from the capability carries the resolved .so path when OK.
            if cap["QUICK_REDUCE"].get("source") == "wheel":
                self._alu_qr_so = str(cap["QUICK_REDUCE"]["reason"])
        super().__init__(*args, **kwargs)

        if self._alu_force_qr and self._alu_qr_so:
            if getattr(self, "qr_comm", None) is None:
                # Stock only builds qr_comm when use_custom_allreduce; build it
                # ourselves so QuickReduce is available independent of ca_comm.
                self.qr_comm = None
            try:
                if self.world_size > 1:
                    self.qr_comm = _AluQuickAllReduce(
                        group=self.cpu_group,
                        device=self.device,
                        force_gfx1030=True,
                        gfx1030_so_path=self._alu_qr_so,
                    )
                    if self.qr_comm.disabled:
                        logger.warning(
                            "ALU QuickReduce initialized but DISABLED "
                            "(group/world_size/arch constraint). "
                            "Falling back to stock AR backends."
                        )
                    else:
                        logger.warning(
                            "ALU wheel gfx1030 QuickReduce ACTIVE "
                            "(router: QUICK<=%d bytes, RCCL above).",
                            _QR_BOUNDARY_BYTES,
                        )
            except Exception as e:  # noqa: BLE001
                self.qr_comm = getattr(self, "qr_comm", None)
                logger.warning(
                    "ALU QuickReduce failed to initialize (%s: %s); "
                    "continuing with stock AR backends.",
                    type(e).__name__,
                    e,
                )

    def all_reduce(self, input_):
        qr_comm = getattr(self, "qr_comm", None)
        if (
            qr_comm is not None
            and getattr(qr_comm, "_gfx1030_experimental", False)
            and not qr_comm.disabled
        ):
            inp_size = input_.numel() * input_.element_size()
            if inp_size <= _QR_BOUNDARY_BYTES and qr_comm.should_quick_allreduce(
                input_
            ):
                out = qr_comm.quick_all_reduce(input_)
                assert out is not None
                return out
            # Measured complement: RCCL above the boundary (mirrors the reference stack).
            pynccl_comm: PyNcclCommunicator | None = getattr(self, "pynccl_comm", None)
            if pynccl_comm is None or pynccl_comm.disabled:
                out = input_.clone()
                torch.distributed.all_reduce(out, group=self.device_group)
                return out
            out = pynccl_comm.all_reduce(input_)
            if out is None:
                out = input_.clone()
                torch.distributed.all_reduce(out, group=self.device_group)
            return out
        return super().all_reduce(input_)
