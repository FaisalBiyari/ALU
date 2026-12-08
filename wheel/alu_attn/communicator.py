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

from alu_attn.custom_ar_policy import agree_custom_ar, custom_ar_blocker
from alu_attn.platform import resolve_capability
from alu_attn.quickreduce.quick_all_reduce import (
    QuickAllReduce as _AluQuickAllReduce,
)

from alu_attn.quickreduce.protocol import phase

logger = init_logger(__name__)


class AluCommunicator(_HostCudaCommunicator):
    def __init__(self, cpu_group, device=None, device_group=None,
                 unique_name="", *args, **kwargs):
        self._alu_qr_comm = None
        self._alu_use_pynccl = False
        self._alu_host_custom_ar = False
        # The host reads its process-wide custom-AR flag during super().__init__
        # and can initiate IPC collectives immediately. Decide collectively
        # BEFORE that point, on the existing TP CPU group, not in all_reduce.
        if unique_name.split(":")[0] == "tp":
            self._alu_host_custom_ar = self._agree_host_custom_ar(cpu_group)
        super().__init__(cpu_group, device, device_group, unique_name, *args, **kwargs)
        if unique_name.split(":")[0] == "tp" and not self._alu_host_custom_ar:
            if (getattr(self, "use_custom_allreduce", False)
                    or any(getattr(self, name, None) is not None for name in
                           ("ca_comm", "aiter_ar_comm", "qr_comm"))):
                raise RuntimeError("host custom AR initialized despite C16-F05 safety gate; restart worker group")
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
            allow_peer_link=unique_name.split(":")[0] == "tp",
        )
        qr = self._alu_qr_comm
        if not qr.disabled:
            def has_pynccl():
                pynccl = getattr(self, "pynccl_comm", None)
                return pynccl is not None and not pynccl.disabled
            votes = phase(qr._gather, qr.world, "host complement", has_pynccl)
            self._alu_use_pynccl = all(vote is True for vote in votes)

    @staticmethod
    def _agree_host_custom_ar(group):
        from vllm.distributed import parallel_state
        from vllm.config import get_current_vllm_config_or_none
        from vllm import envs
        dist = torch.distributed
        # The supported TP path is a registered Gloo CPU group. Do not
        # enter host custom IPC when we cannot prove collective agreement
        # (e.g. an unqualified stateless/exotic TP transport).
        try:
            world = dist.get_world_size(group=group)
            backend = str(dist.get_backend(group)).lower()
        except Exception as exc:
            raise RuntimeError("ALU custom AR requires a registered TP Gloo CPU group") from exc
        if world <= 0 or backend != "gloo":
            raise RuntimeError("ALU custom AR requires a registered TP Gloo CPU group")
        if world == 1:
            return False

        def gather(vote):
            values = [None] * world
            dist.all_gather_object(values, vote, group=group)
            return values

        def local():
            try:
                reason = custom_ar_blocker(
                    get_current_vllm_config_or_none(),
                    enabled=resolve_capability()["CUSTOM_AR"]["enabled"],
                    batch_invariant=bool(getattr(envs, "VLLM_BATCH_INVARIANT", False)),
                )
                if reason is None and getattr(parallel_state, "_ENABLE_CUSTOM_ALL_REDUCE", None) is not True:
                    reason = "host worker did not enable custom AR"
            except Exception as exc:
                reason = f"local policy unavailable ({type(exc).__name__})"
            if reason is not None:
                logger.info("ALU host custom AR local vote OFF: %s", reason)
            return reason is None

        allowed = agree_custom_ar(gather, world, local)
        if not allowed:
            # Public host setter, before any host resources are constructed.
            # Never re-enable a host/user disable, never toggle during replay.
            parallel_state.set_custom_all_reduce(False)
            logger.info("ALU host custom AR OFF by TP consensus; retaining host fallback")
        else:
            logger.info("ALU host custom AR permitted by unanimous eager TP consensus")
        return allowed

    def all_reduce(self, input_):
        # Explicitly eager host custom AR is not qualified for arbitrary
        # external capture. Reject instead of silently changing collectives.
        # QR's independent serialized-graph opt-in remains available when
        # the host custom AR gate is off.
        if self._alu_host_custom_ar and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("C16-F05: host custom AR is eager-only; restart worker group")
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
