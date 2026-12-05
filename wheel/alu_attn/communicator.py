# SPDX-License-Identifier: GPL-3.0-only
"""ALU vLLM communicator with collectively qualified QuickReduce.

Keep the inherited communicator and its stock resources intact. Local QR
capability is a vote, never a reason to skip a supported group's handshake.
"""
from __future__ import annotations

import torch
from vllm.distributed.device_communicators.cuda_communicator import (
    CudaCommunicator as _HostCudaCommunicator,
)
from vllm.logger import init_logger

from alu_attn.platform import resolve_capability
from alu_attn.quickreduce.quick_all_reduce import (
    QuickAllReduce as _AluQuickAllReduce,
)

from alu_attn.quickreduce.protocol import phase

logger = init_logger(__name__)


class AluCommunicator(_HostCudaCommunicator):
    def __init__(self, *args, **kwargs):
        self._alu_qr_comm = None
        self._alu_use_pynccl = False
        super().__init__(*args, **kwargs)
        if self.world_size not in (2, 4):
            return
        force, path = False, None
        try:
            cap = resolve_capability()["QUICK_REDUCE"]
            force = bool(cap["enabled"])
            if force and cap.get("source") == "wheel":
                path = str(cap["reason"])
        except Exception as exc:
            logger.warning("ALU QuickReduce local capability failed: %s", exc)
        # Even a rank with a missing binary, disabled component, or failed
        # capability probe must participate. CollectiveFailure propagates.
        self._alu_qr_comm = _AluQuickAllReduce(
            group=self.cpu_group, device=self.device,
            force_gfx1030=force, gfx1030_so_path=path,
            require_eager_config=True,
        )
        qr = self._alu_qr_comm
        if not qr.disabled:
            def has_pynccl():
                pynccl = getattr(self, "pynccl_comm", None)
                return pynccl is not None and not pynccl.disabled
            votes = phase(qr._gather, qr.world, "host complement", has_pynccl)
            self._alu_use_pynccl = all(vote is True for vote in votes)

    def all_reduce(self, input_):
        qr = self._alu_qr_comm
        if qr is not None and not qr.disabled:
            if qr.should_quick_allreduce(input_):
                return qr.quick_all_reduce(input_)
            # Preserve the measured complement for an active ALU QR group.
            if self._alu_use_pynccl:
                pynccl = getattr(self, "pynccl_comm", None)
                if pynccl is None or pynccl.disabled:
                    raise RuntimeError("QuickReduce host complement changed; restart worker group")
                out = pynccl.all_reduce(input_)
                if out is None:
                    raise RuntimeError("QuickReduce host complement returned no output; restart worker group")
                return out
            out = input_.clone()
            torch.distributed.all_reduce(out, group=self.device_group)
            return out
        return super().all_reduce(input_)

    def destroy(self):
        # vLLM must call this collectively before CPU group destruction, with
        # graph replay and new submissions stopped. Do not hide close errors.
        qr = self._alu_qr_comm
        if qr is not None:
            qr.close()
            self._alu_qr_comm = None
        return super().destroy()
