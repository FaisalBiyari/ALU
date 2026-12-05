# SPDX-License-Identifier: GPL-3.0-only
# SPDX-FileCopyrightText: Copyright contributors to the ALU project
"""alu_attn.quickreduce.quick_all_reduce -- ALU's own QuickReduce host wrapper.

This module is an original ALU implementation (written from scratch for the
ALU Platform; see docs/PURITY.md). It is NOT derived from any upstream
all-reduce wrapper. It speaks to the bundled gfx1030 QuickReduce device
kernel through its six-function native ABI and nothing else.

Role in the stack
-----------------
``alu_attn.communicator.AluCommunicator`` (the only consumer) swaps an
instance of :class:`QuickAllReduce` in as ``qr_comm``. Every tensor-parallel
collective then hits the communicator router, which asks this object two
questions -- "is this tensor mine?" (:meth:`should_quick_allreduce`) and
"reduce it" (:meth:`quick_all_reduce`) -- and falls back to the inherited
stock backends whenever this object says no or fails to initialize.

Design notes
------------
* Activation is code-wired, never env-wired: the wheel must behave
  identically under a plain ``vllm serve`` and a service supervisor, so no
  ``VLLM_ROCM_*`` variable is read here.
* The gfx1030 kernel implements the FP (no-quantization) regime only. The
  router boundary below is a measured constant from the gfx1030 XGMI TP4
  fp16 sweep, not a tuning guess: tensors up to and including
  ``_BOUNDARY_BYTES`` go to QuickReduce, larger ones are better served by
  the host collective stack, and that complement is handled by the
  communicator, not here.
* No CUDA-graph plumbing is required: the kernel exchanges through a static
  IPC staging buffer allocated once in :meth:`_establish`, which is also why
  capture-time replay stays correct.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.distributed as dist

from alu_attn.hardware import disabled_by, eligible_device_index

from vllm.distributed.parallel_state import in_the_same_node_as
from vllm.distributed.utils import is_weak_contiguous
from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)

# Measured on the gfx1030 XGMI clique (TP4, fp16): QuickReduce wins up to
# and including this many payload bytes; above it the host stack is faster.
_BOUNDARY_BYTES = 327_680

# The FP regime is the only codec the bundled kernel provides. The integer
# value must stay in sync with the kernel's regime enum (FP = 0).
_REGIME_FP = 0

_WORLD_SIZES = (2, 4, 8)
_WIRE_DTYPES = (torch.float16, torch.bfloat16)
# One alignment unit required by the kernel's vectorized IPC access.
_ALIGN_BYTES = 16

# Six entry points the bundled native module must expose.
_NATIVE_API = (
    "init_custom_qr",
    "qr_destroy",
    "qr_get_handle",
    "qr_open_handles",
    "qr_all_reduce",
    "qr_max_size",
)


class _NativeQR:
    """Thin adapter over one importlib-loaded QuickReduce extension module."""

    def __init__(self, so_path: str) -> None:
        path = Path(so_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"QuickReduce native module missing: {path}")
        spec = importlib.util.spec_from_file_location(
            path.stem, path
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot build import spec for {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        absent = [name for name in _NATIVE_API if not hasattr(module, name)]
        if absent:
            raise AttributeError(
                f"QuickReduce module {path.name} lacks ABI symbols {absent}"
            )
        self.module = module
        self.path = str(path.resolve())

    def stage(self, rank: int, world: int, capacity_bytes: int) -> int:
        return self.module.init_custom_qr(rank, world, capacity_bytes)

    def discard(self, handle_ptr: int) -> None:
        self.module.qr_destroy(handle_ptr)

    def my_handle(self, handle_ptr: int):
        return self.module.qr_get_handle(handle_ptr)

    def bind_peers(self, handle_ptr: int, peer_handles: list) -> None:
        self.module.qr_open_handles(handle_ptr, peer_handles)

    def reduce(self, handle_ptr, src, dst, regime: int, cast_bf16_to_fp16: bool):
        self.module.qr_all_reduce(
            handle_ptr, src, dst, regime, cast_bf16_to_fp16
        )


@dataclass
class _Verdict:
    """Outcome of the eligibility review, with a human-readable trail."""

    ok: bool = False
    blockers: list[str] = field(default_factory=list)

    def reject(self, reason: str) -> None:
        self.blockers.append(reason)


def _model_dtype():
    """Model dtype if the host config is reachable, else None (tests)."""
    try:
        from vllm.config import get_current_vllm_config_or_none

        cfg = get_current_vllm_config_or_none()
        return getattr(getattr(cfg, "model_config", None), "dtype", None)
    except Exception:
        return None


class QuickAllReduce:
    """QuickReduce client for gfx1030, backed by the wheel-bundled kernel.

    Public surface consumed by ``alu_attn.communicator``:

    * ``QuickAllReduce(group, device, *, force_gfx1030, gfx1030_so_path)``
    * ``.disabled`` / ``._gfx1030_experimental``
    * ``.should_quick_allreduce(tensor)`` -> bool
    * ``.quick_all_reduce(tensor[, out=...])`` -> tensor
    * ``.close()``

    Any condition it cannot satisfy yields a disabled instance plus a loud
    log line; the communicator then transparently uses stock backends.
    """

    def __init__(
        self,
        group,
        device=None,
        *,
        force_gfx1030: bool = False,
        gfx1030_so_path: str | None = None,
    ) -> None:
        self.disabled = True
        self._gfx1030_experimental = False
        self._native: _NativeQR | None = None
        self._ipc_ptr = 0
        self._cast_bf16 = False

        review = _Verdict()
        blocker = disabled_by("QUICK_REDUCE")
        if blocker:
            review.reject(f"disabled ({blocker})")
            self._explain(review)
            return
        if not (force_gfx1030 and gfx1030_so_path):
            # Plain instantiation on gfx1030 is out of scope by design: the
            # stock kernel set has no gfx1030 QuickReduce binary, so we stay
            # disabled and let the host stack own all-reduce.
            review.reject("activation requires force_gfx1030 + explicit .so path")
            self._explain(review)
            return

        self.group = group
        self.rank = dist.get_rank(group=group)
        self.world = dist.get_world_size(group=group)

        if self.world == 1:
            review.reject("single-rank group (nothing to reduce)")
            self._explain(review, quiet=True)
            return
        if self.world not in _WORLD_SIZES:
            review.reject(f"world size {self.world} not in {_WORLD_SIZES}")
            self._explain(review)
            return
        if dist.get_backend(group) == dist.Backend.NCCL:
            review.reject("must attach to a non-NCCL (CPU) group")
            self._explain(review)
            return
        if not all(in_the_same_node_as(group, source_rank=0)):
            review.reject("group spans multiple nodes")
            self._explain(review)
            return

        if not self._peers_reachable(device):
            review.reject("group has ineligible GPU(s), duplicate devices, or lacks a connected P2P clique")
            self._explain(review)
            return

        dtype = _model_dtype()
        if dtype is not None and dtype not in _WIRE_DTYPES:
            review.reject(f"model dtype {dtype} not fp16/bf16")
            self._explain(review)
            return
        # gfx1030 has no native bf16 datapath; bf16 models are cast into the
        # fp16 kernel instead of being fed emulated bf16 (measured faster).
        self._cast_bf16 = dtype == torch.bfloat16

        try:
            self._native = _NativeQR(gfx1030_so_path)
            self._establish()
        except Exception as exc:  # noqa: BLE001 -- never break the server
            review.reject(f"{type(exc).__name__}: {exc}")
            self._ipc_ptr = 0
            self._explain(review)
            return

        self._gfx1030_experimental = True
        self.disabled = False
        logger.warning_once(
            "ALU QuickReduce (gfx1030) active: kernel=%s | router: mine at "
            "<= %d bytes (FP regime, bf16->fp16 cast=%s); the communicator "
            "routes everything larger to the host stack.",
            Path(self._native.path).name,
            _BOUNDARY_BYTES,
            self._cast_bf16,
        )

    # ------------------------------------------------------------------ init

    def _peers_reachable(self, device) -> bool:
        """Collectively require eligible, distinct, directly connected GPUs.

        All ranks entering this CPU-group check send a vote even if their
        local device cannot be resolved. No IPC allocation precedes the vote.
        A uniform ALU configuration on every participating rank is required.
        """
        physical = -1
        ordinal = eligible_device_index(device, "QUICK_REDUCE")
        if ordinal is not None:
            try:
                physical = int(current_platform.visible_device_id_to_physical_device_id(ordinal))
                self.device = torch.device(f"cuda:{ordinal}")
            except Exception:
                physical = -1
        try:
            seen = [None] * self.world
            dist.all_gather_object(seen, physical, group=self.group)
            connected = False
            if all(isinstance(i, int) and i >= 0 for i in seen) and len(set(seen)) == self.world:
                try:
                    connected = bool(current_platform.is_fully_connected(seen))
                except Exception:
                    pass
            votes = [None] * self.world
            dist.all_gather_object(votes, connected, group=self.group)
            return all(vote is True for vote in votes)
        except Exception:
            return False

    def _establish(self) -> None:
        """Allocate the static IPC staging area and exchange peer handles."""
        assert self._native is not None
        self._ipc_ptr = self._native.stage(self.rank, self.world, _BOUNDARY_BYTES)
        mine = self._native.my_handle(self._ipc_ptr)
        gathered: list = [None] * self.world
        dist.all_gather_object(gathered, mine, group=self.group)
        self._native.bind_peers(self._ipc_ptr, gathered)

    @staticmethod
    def _explain(review: _Verdict, quiet: bool = False) -> None:
        if not review.blockers:
            return
        line = "ALU QuickReduce stays off: " + "; ".join(review.blockers)
        (logger.debug if quiet else logger.warning)(line)

    # ------------------------------------------------------------------ hot path

    def should_quick_allreduce(self, inp: torch.Tensor) -> bool:
        """Routing answer: can *this* tensor ride the QuickReduce kernel?"""
        if self.disabled or self._native is None:
            return False
        if inp.device != self.device:
            return False
        if inp.dtype not in _WIRE_DTYPES:
            return False
        if inp.numel() == 0:
            return False
        payload = inp.numel() * inp.element_size()
        if payload % _ALIGN_BYTES or payload > _BOUNDARY_BYTES:
            return False
        return is_weak_contiguous(inp)

    def quick_all_reduce(self, inp: torch.Tensor, *, out: torch.Tensor | None = None):
        """Out-of-place reduction of ``inp`` across the tensor-parallel group.

        No graph-mode distinction is needed: the kernel stages through the
        IPC buffer created once in :meth:`_establish`.
        """
        if not self.should_quick_allreduce(inp):
            raise RuntimeError("QuickReduce input is ineligible or belongs to a different device")
        if out is None:
            out = torch.empty_like(inp)
        elif out.device != self.device:
            raise RuntimeError("QuickReduce output belongs to a different device")
        assert self._native is not None and self._ipc_ptr
        self._native.reduce(
            self._ipc_ptr, inp, out, _REGIME_FP, self._cast_bf16
        )
        return out

    # -------------------------------------------------------------- teardown

    def close(self) -> None:
        if self._ipc_ptr and self._native is not None:
            try:
                self._native.discard(self._ipc_ptr)
            finally:
                self._ipc_ptr = 0
                self.disabled = True

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass
