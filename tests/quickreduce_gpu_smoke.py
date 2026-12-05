# SPDX-License-Identifier: GPL-3.0-only
"""Opt-in real TP2/TP4 QuickReduce smoke test. Run only with rebuilt wheels."""
from datetime import timedelta
import os
from pathlib import Path

import torch
import torch.distributed as dist


def main():
    if os.getenv("ALU_TEST_QR_GPU") != "1":
        raise SystemExit("Set ALU_TEST_QR_GPU=1 on an isolated qualified GPU group")
    if not torch.version.hip:
        raise RuntimeError("ROCm PyTorch required")
    from alu_attn.quickreduce.quick_all_reduce import QuickAllReduce
    from alu_attn.quickreduce.protocol import phase
    import alu_attn.quickreduce as package

    dist.init_process_group("gloo", timeout=timedelta(seconds=90))
    rank, world = dist.get_rank(), dist.get_world_size()
    if world not in (2, 4):
        raise RuntimeError("Run with two or four local processes")
    ordinal = int(os.environ["LOCAL_RANK"])
    if os.getenv("ALU_QR_TEST_REVERSE") == "1":
        ordinal = world - 1 - ordinal
    device = torch.device(f"cuda:{ordinal}")
    torch.cuda.set_device(device)
    path = str(Path(package.__file__).parent / "qr_gfx1030_vllm034.so")
    group = dist.group.WORLD

    def new_qr():
        return QuickAllReduce(group, device, force_gfx1030=True,
                              gfx1030_so_path=path)

    def gather(vote):
        values = [None] * world
        dist.all_gather_object(values, vote, group=group)
        return values

    qr = new_qr()
    if qr.disabled:
        raise RuntimeError("QuickReduce unexpectedly disabled; inspect startup votes")
    # Cross the default mode cutoff and exercise changing tile counts. Integer
    # FP16 values keep the expected result exact for this small test.
    for n in (8, 8192, 16384, 16392, 163840, 8, 32768, 8192) * 3:
        x = (torch.arange(n, device=device) % 13 - 6).half() + rank
        if rank == 0:
            backing = torch.empty((n, 2), device=device, dtype=torch.float16)
            backing[:, 0].copy_(x)
            x = backing[:, 0]
        elif rank == 1:
            backing = torch.empty(n + 1, device=device, dtype=torch.float16)
            backing[1:].copy_(x)
            x = backing[1:]
        out = qr.quick_all_reduce(x)
        def check():
            torch.cuda.synchronize(device)
            expected = ((torch.arange(n, device=device) % 13 - 6) * world
                        + world * (world - 1) // 2).half()
            torch.testing.assert_close(out, expected, atol=0, rtol=0)
        phase(gather, world, "smoke result", check)
    assert not qr.should_quick_allreduce(torch.empty(8, device=device, dtype=torch.bfloat16))
    assert not qr.should_quick_allreduce(torch.empty(163848, device=device, dtype=torch.float16))
    qr.close()

    # Inject one local disable without changing collective participation.
    key = "ALU_DISABLE_QUICK_REDUCE"
    previous = os.environ.get(key)
    try:
        if rank == 1:
            os.environ[key] = "1"
        rejected = new_qr()
        assert rejected.disabled
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous
    dist.destroy_process_group()
    if rank == 0:
        print("QuickReduce smoke passed")


if __name__ == "__main__":
    main()
