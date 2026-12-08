# SPDX-License-Identifier: GPL-3.0-only
# SPDX-FileCopyrightText: Copyright contributors to the ALU project
"""ALU gfx1030 QuickReduce host wrapper, with collective IPC lifecycle."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from threading import RLock

import torch
import torch.distributed as dist

from alu_attn.hardware import disabled_by, eligible_device_index, env_set
from alu_attn.quickreduce.protocol import (
    CollectiveFailure, StageRejected, establish, phase, release,
    validate_members, wire_eligible, select_peer_mode,
)
from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)

_BOUNDARY_BYTES = 327_680
_REGIME_FP = 0
_WORLD_SIZES = (2, 4)
_WIRE_DTYPES = (torch.float16,)
_ALIGN_BYTES = 16
_LIFECYCLE_ABI = 4
_NATIVE_API = (
    "init_custom_qr", "qr_destroy", "qr_get_handle", "qr_open_handles",
    "qr_all_reduce", "qr_max_size", "qr_device_identity", "qr_2shot_threshold",
    "qr_quiesce", "qr_close_peers", "qr_peer_access", "qr_peer_probe", "qr_diag",
)


class _NativeQR:
    def __init__(self, so_path: str) -> None:
        path = Path(so_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"QuickReduce native module missing: {path}")
        spec = importlib.util.spec_from_file_location(path.stem, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot build import spec for {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        if getattr(module, "QR_LIFECYCLE_ABI", None) != _LIFECYCLE_ABI:
            raise RuntimeError("QuickReduce lifecycle ABI mismatch; rebuild the development wheel")
        absent = [name for name in _NATIVE_API if not callable(getattr(module, name, None))]
        if absent:
            raise AttributeError(f"QuickReduce module {path.name} lacks ABI symbols {absent}")
        self.module = module
        self.path = str(path.resolve())

    def stage(self, rank, world, capacity_bytes, device, threshold, serialized_graph, peer_mode):
        return self.module.init_custom_qr(rank, world, capacity_bytes, device, threshold,
                                          serialized_graph, peer_mode)

    def my_handle(self, ptr):
        return self.module.qr_get_handle(ptr)

    def bind_peers(self, ptr, handles):
        self.module.qr_open_handles(ptr, handles)

    def quiesce(self, ptr):
        self.module.qr_quiesce(ptr)

    def close_peers(self, ptr):
        self.module.qr_close_peers(ptr)

    def discard(self, ptr):
        self.module.qr_destroy(ptr)

    def reduce(self, ptr, src, dst):
        self.module.qr_all_reduce(ptr, src, dst, _REGIME_FP, False)


def _model_config():
    try:
        from vllm.config import get_current_vllm_config_or_none
        cfg = get_current_vllm_config_or_none()
        return getattr(cfg, "model_config", None)
    except Exception:
        return None


class QuickAllReduce:
    """All participants of a supported CPU group must enter construction/close.

    Only unanimous preparation and IPC binding enable native routing. Local
    failures are recoverable only after group agreement and safe rollback.
    Transport errors and native execution errors require worker-group restart.
    """

    def __init__(self, group, device=None, *, force_gfx1030=False,
                 gfx1030_so_path=None, require_eager_config=False, allow_peer_link=True):
        self.disabled = True
        self._gfx1030_experimental = False
        self._native = None
        self._ipc_ptr = 0
        self._poisoned = False
        self._peer_mode = False
        self._peer_probe_rounds = 0
        self._submission_lock = RLock()
        self.group = group
        self.rank = dist.get_rank(group=group)
        self.world = dist.get_world_size(group=group)
        # Group properties, unlike local capability or dtype, are common to
        # every participant. Only these checks may bypass the vote.
        if self.world not in _WORLD_SIZES:
            return
        if str(dist.get_backend(group)).lower() != "gloo":
            logger.warning("ALU QuickReduce stays off: Gloo CPU group required")
            return

        def prepare():
            blocker = disabled_by("QUICK_REDUCE")
            if blocker:
                raise RuntimeError(f"disabled ({blocker})")
            if not (force_gfx1030 and gfx1030_so_path):
                raise RuntimeError("local capability or native path unavailable")
            from vllm import envs
            if getattr(envs, "VLLM_BATCH_INVARIANT", False):
                raise RuntimeError("host batch invariance requested")
            model = _model_config()
            dtype = getattr(model, "dtype", None)
            self._serialized_graph = env_set("ALU_QR_SERIALIZED_GRAPH")
            if not self._serialized_graph and (require_eager_config or model is not None):
                if getattr(model, "enforce_eager", None) is not True:
                    raise RuntimeError("graph-capable/unknown serving mode; enable eager or explicitly opt in to serialized QuickReduce graphs")
            if dtype is not None and dtype not in _WIRE_DTYPES:
                raise RuntimeError(f"model dtype {dtype}: QuickReduce is FP16-only")
            ordinal = eligible_device_index(device, "QUICK_REDUCE")
            if ordinal is None:
                raise RuntimeError("ineligible or unavailable selected device")
            physical = int(current_platform.visible_device_id_to_physical_device_id(ordinal))
            self.device = torch.device(f"cuda:{ordinal}")
            self._native = _NativeQR(gfx1030_so_path)
            module = self._native.module
            # Same kernel boot ID is a prerequisite, not proof of IPC access;
            # the bind vote is the actual IPC test.
            boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
            self._threshold = module.qr_2shot_threshold()
            return (boot_id, physical, module.qr_device_identity(ordinal),
                    module.QR_LIFECYCLE_ABI, module.qr_max_size(), self._threshold,
                    self._serialized_graph)

        def topology(members):
            physical = validate_members(members, _BOUNDARY_BYTES)
            if self._peer_mode:
                # Each rank checks its own outgoing edges by visible BDF;
                # unanimous success proves all ordered pairs were checked.
                if self._native.module.qr_peer_access(
                        self.device.index, [m[2] for m in members]) is not True:
                    raise RuntimeError("experimental peer route lacks directional HIP access")
            elif not current_platform.is_fully_connected(physical):
                raise RuntimeError("group lacks a host-qualified P2P clique")

        try:
            members = phase(self._gather, self.world, "prepare", prepare)
            def peer_policy():
                requested = allow_peer_link and env_set("ALU_QR_ALLOW_PCIE")
                if requested and os.environ.get("ALU_CI_ISOLATED_RUNNER") != "1":
                    raise RuntimeError("experimental peer-link QuickReduce requires isolated qualification")
                return requested
            votes = phase(self._gather, self.world, "peer-link policy", peer_policy)
            # Selection runs inside a vote so all ranks reject a disagreement.
            def select():
                self._peer_mode = select_peer_mode(votes)
            phase(self._gather, self.world, "peer-link consensus", select)
            phase(self._gather, self.world, "topology", lambda: topology(members))
            establish(self._gather, self.world, self._stage, self._bind,
                      self._quiesce, self._close_peers, self._discard,
                      probe=self._probe if self._peer_mode else None)
        except StageRejected as exc:
            logger.warning("ALU QuickReduce stays off on all ranks: %s", exc)
            return
        # CollectiveFailure deliberately propagates. Returning disabled here
        # could strand another rank in the native collective or free live IPC.

        self._gfx1030_experimental = True
        self.disabled = False
        logger.warning_once(
            "ALU QuickReduce active (lifecycle ABI 4, %s): %s, TP%d, FP16 <= %d bytes",
            "experimental-peer/fenced/probe-passed" if self._peer_mode else "host-clique",
            Path(self._native.path).name, self.world, _BOUNDARY_BYTES,
        )

    def _gather(self, value):
        result = [None] * self.world
        dist.all_gather_object(result, value, group=self.group)
        return result

    def _stage(self):
        self._ipc_ptr = self._native.stage(
            self.rank, self.world, _BOUNDARY_BYTES, self.device.index, self._threshold,
            self._serialized_graph, self._peer_mode)
        if not self._ipc_ptr:
            raise RuntimeError("native stage returned no handle")
        return self._native.my_handle(self._ipc_ptr)

    def _bind(self, handles):
        self._native.bind_peers(self._ipc_ptr, handles)

    def _probe(self, round_no):
        passed = self._native.module.qr_peer_probe(self._ipc_ptr, round_no)
        if passed is True:
            self._peer_probe_rounds = round_no
        elif passed is False:
            logger.warning("QuickReduce peer probe round %d rejected; diagnostic bits=%s",
                           round_no, self._native.module.qr_diag(self._ipc_ptr)[0])
        else:
            raise RuntimeError("malformed native peer probe result")
        return passed

    def _quiesce(self):
        if self._ipc_ptr:
            self._native.quiesce(self._ipc_ptr)

    def _close_peers(self):
        if self._ipc_ptr:
            self._native.close_peers(self._ipc_ptr)

    def _discard(self):
        if self._ipc_ptr:
            self._native.discard(self._ipc_ptr)
            self._ipc_ptr = 0

    def should_quick_allreduce(self, inp):
        if self._poisoned:
            raise RuntimeError("QuickReduce communicator failed; restart the worker group")
        if self.disabled or self._native is None:
            return False
        # Rank-local pointer alignment/strides must not change the collective
        # route. Normalize a view on the selected route, not via RCCL fallback.
        return wire_eligible(inp.numel(), inp.element_size(),
                             inp.dtype in _WIRE_DTYPES, _BOUNDARY_BYTES)

    def quick_all_reduce(self, inp, *, out=None):
        with self._submission_lock:
            return self._submit(inp, out=out)

    def _submit(self, inp, *, out=None):
        if not self.should_quick_allreduce(inp):
            raise RuntimeError("QuickReduce payload is ineligible")
        try:
            if inp.device != self.device:
                raise RuntimeError("QuickReduce input must be on the selected GPU")
            src = inp.contiguous()
            if src.data_ptr() % _ALIGN_BYTES:
                src = src.clone(memory_format=torch.contiguous_format)
            if out is None:
                out = torch.empty(inp.shape, dtype=inp.dtype, device=self.device)
            elif (out.device != self.device or out.dtype != inp.dtype or
                  out.shape != inp.shape or not out.is_contiguous() or
                  out.data_ptr() % _ALIGN_BYTES):
                raise RuntimeError("QuickReduce output must match and be contiguous and aligned")
            self._native.reduce(self._ipc_ptr, src, out)
            return out
        except Exception:
            # Never try another collective after entering the native route.
            self._poisoned = True
            raise

    def close(self):
        with self._submission_lock:
            self._close()

    def _close(self):
        """Collective teardown; call on all ranks before destroying the CPU group.

        The caller must have stopped graph replay and new collective submissions.
        No destructor runs a collective or unilaterally frees exported memory.
        """
        if self.disabled:
            return
        self.disabled = True
        self._gfx1030_experimental = False
        try:
            release(self._gather, self.world, self._quiesce, self._close_peers, self._discard)
        except CollectiveFailure:
            self._poisoned = True
            raise
