# SPDX-License-Identifier: GPL-3.0-only
"""Opt-in real TP2/TP4 QuickReduce smoke test. Run only with rebuilt wheels."""
from datetime import timedelta
import json
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist


def main():
    if os.getenv("ALU_TEST_QR_GPU") != "1" or os.getenv("ALU_CI_ISOLATED_RUNNER") != "1":
        raise SystemExit("Reserve an isolated qualified GPU group and set ALU_TEST_QR_GPU=1 and ALU_CI_ISOLATED_RUNNER=1")
    if not torch.version.hip:
        raise RuntimeError("ROCm PyTorch required")
    from alu_attn.quickreduce.quick_all_reduce import QuickAllReduce
    from alu_attn.quickreduce.protocol import phase
    from alu_attn.hardware import env_set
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
    expected_peer = os.environ.get("ALU_QR_TEST_PEER", "0") == "1"
    extended = os.environ.get("ALU_QR_TEST_EXTENDED", "0") == "1"
    if expected_peer != env_set("ALU_QR_ALLOW_PCIE"):
        raise RuntimeError("requested smoke route and explicit peer-link policy differ")
    if expected_peer and os.environ.get("ALU_CI_ISOLATED_RUNNER") != "1":
        raise RuntimeError("experimental peer-link smoke requires isolated qualification")

    def new_qr(cls=QuickAllReduce):
        return cls(group, device, force_gfx1030=True,
                              gfx1030_so_path=path)

    def gather(vote):
        values = [None] * world
        dist.all_gather_object(values, vote, group=group)
        return values

    qr = new_qr()
    if qr.disabled:
        raise RuntimeError("QuickReduce unexpectedly disabled; inspect startup votes")
    if qr._peer_mode is not expected_peer or qr._peer_probe_rounds != (4 if expected_peer else 0):
        raise RuntimeError("unexpected selected QuickReduce topology route or probe count")
    peer_probe_rounds = qr._peer_probe_rounds
    pci_identity = qr._native.module.qr_device_identity(ordinal)
    # RCCL is a separate device group; do not use it as a rank-local fallback.
    rccl = dist.new_group(backend="nccl", timeout=timedelta(seconds=90))
    exact_cases = 0
    fractional = []
    # Cross the default mode cutoff, parity reuse, partial tiles and boundary.
    # Integer FP16 values keep the expected result exact for this test.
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
        rccl_out = x.contiguous().clone()
        dist.all_reduce(rccl_out, group=rccl)
        def check_rccl():
            torch.cuda.synchronize(device)
            torch.testing.assert_close(out, rccl_out, atol=0, rtol=0)
        phase(gather, world, "exact RCCL parity", check_rccl)
        exact_cases += 1

    # Independent CPU reference: known rank order, original FP16 inputs,
    # sequential RN half additions. Powers-of-two grid avoids subnormal
    # cancellation, and bounded values avoid overflow. RCCL may use a
    # different reduction tree; check its own FP64 forward-error bound.
    generator = torch.Generator(device="cpu").manual_seed(160034)
    unit = 2.0 ** -11
    gamma = (world - 1) * unit / (1.0 - (world - 1) * unit)
    for n in (8, 8200, 16384, 16392, 65544, 163840):
        inputs = [(torch.randint(-8192, 8193, (n,), generator=generator).float()
                   / 1024).half() for _ in range(world)]
        reference = torch.stack(inputs).double().sum(dim=0)
        bound = gamma * torch.stack(inputs).double().abs().sum(dim=0)
        ordered = torch.zeros_like(inputs[0])
        for value in inputs:
            ordered = (ordered.float() + value.float()).half()
        x = inputs[rank].to(device)
        out = qr.quick_all_reduce(x)
        def check_fractional():
            torch.cuda.synchronize(device)
            actual = out.cpu()
            torch.testing.assert_close(actual, ordered, atol=0, rtol=0)
            error = (actual.double() - reference).abs()
            if not torch.isfinite(actual).all() or not torch.all(error <= bound):
                raise AssertionError("native FP16 reduction exceeds predeclared forward-error bound")
            return float(error.max())
        native_errors = phase(gather, world, "ordered FP16 reference", check_fractional)
        rccl_out = x.clone()
        dist.all_reduce(rccl_out, group=rccl)
        def check_fractional_rccl():
            torch.cuda.synchronize(device)
            actual = rccl_out.cpu()
            error = (actual.double() - reference).abs()
            if not torch.isfinite(actual).all() or not torch.all(error <= bound):
                raise AssertionError("RCCL FP16 reduction exceeds predeclared forward-error bound")
            return (float(error.max()), float((actual.double() - out.cpu().double()).abs().max()))
        rccl_errors = phase(gather, world, "RCCL FP64 reference", check_fractional_rccl)
        fractional.append({"elements": n, "native_max_abs": max(native_errors),
                           "rccl_max_abs": max(x[0] for x in rccl_errors),
                           "native_rccl_max_abs": max(x[1] for x in rccl_errors),
                           "max_bound": float(bound.max())})

    # Small synchronized timing observations only, not serving benchmarks.
    # Preallocated aligned zeros avoid changing values on in-place RCCL.
    timings = []
    for n in (5120, 16384, 32768, 163840):
        source = torch.zeros(n, dtype=torch.float16, device=device)
        target = torch.empty_like(source)
        stock = torch.zeros_like(source)
        def sample(fn):
            for _ in range(8):
                fn()
            torch.cuda.synchronize(device)
            dist.barrier()
            start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(32):
                fn()
            stop.record()
            stop.synchronize()
            elapsed_us = start.elapsed_time(stop) * 1000 / 32
            if not math.isfinite(elapsed_us) or elapsed_us <= 0:
                raise RuntimeError("invalid collective timing sample")
            return elapsed_us
        native_us = sample(lambda: qr.quick_all_reduce(source, out=target))
        rccl_us = sample(lambda: dist.all_reduce(stock, group=rccl))
        pairs = phase(gather, world, "latency sample", lambda: (native_us, rccl_us))
        timings.append({"elements": n, "rank_samples_us": [list(pair) for pair in pairs]})

    stress_checks = 0
    wrong_current_device_checked = False
    if extended:
        # Queue distinct inputs/outputs on the same owning stream with no
        # inter-call synchronization. Check every result at the burst boundary.
        # Exercise short/partial/max tiles and alternating parity/modes.
        sizes = (8, 8192, 8200, 16384, 16392, 163840, 8, 65544)
        for burst in range(32):
            pending = []
            for j,n in enumerate(sizes):
                bias = ((burst*len(sizes)+j) % 17)-8
                x = (torch.arange(n, device=device) % 13 - 6 + bias + rank).half()
                pending.append((x, qr.quick_all_reduce(x), n, bias))
            def check_burst():
                torch.cuda.synchronize(device)
                for _,actual,n,bias in pending:
                    expected = ((torch.arange(n, device=device) % 13 - 6 + bias)*world
                                + world*(world-1)//2).half()
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            phase(gather,world,"queued changing-payload stress",check_burst)
            stress_checks += len(pending)
        # The owning visible GPU must be used even when the calling thread's
        # current device differs. No wrong-device tensor enters a collective.
        x = torch.full((8192,),rank+1,device=device,dtype=torch.float16)
        try:
            torch.cuda.set_device((ordinal+1)%world)
            result = qr.quick_all_reduce(x)
        finally:
            torch.cuda.set_device(device)
        def check_current_device():
            torch.cuda.synchronize(device)
            torch.testing.assert_close(result,torch.full_like(result,world*(world+1)//2),atol=0,rtol=0)
        phase(gather,world,"explicit owning device despite current device",check_current_device)
        wrong_current_device_checked = True

    assert not qr.should_quick_allreduce(torch.empty(8, device=device, dtype=torch.bfloat16))
    assert not qr.should_quick_allreduce(torch.empty(163848, device=device, dtype=torch.float16))
    qr.close()
    graph_checks = 0
    graph_probe_rounds = 0
    graph_stress_checks = 0

    # Serialized graph qualification is separate from the default eager
    # smoke. A fresh group binds to its capture stream on the first launch.
    if os.getenv("ALU_QR_TEST_GRAPH") == "1":
        if os.getenv("ALU_QR_SERIALIZED_GRAPH") != "1":
            raise RuntimeError("explicit serialized-graph opt-in required")
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        graph_qr = new_qr()
        if (graph_qr.disabled or graph_qr._peer_mode is not expected_peer
                or graph_qr._peer_probe_rounds != (4 if expected_peer else 0)):
            raise RuntimeError("serialized graph QuickReduce route or probe mismatch")
        graph_probe_rounds = graph_qr._peer_probe_rounds
        # Keep two shapes on the same capture stream, across the native
        # threshold. Inputs/outputs and graph remain alive through replay.
        sizes = (8192, 32768)
        with torch.cuda.stream(stream):
            inputs = [torch.empty(n, device=device, dtype=torch.float16) for n in sizes]
            for tensor in inputs:
                tensor.fill_(rank + 1)
                graph_qr.quick_all_reduce(tensor)
        stream.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outputs = [graph_qr.quick_all_reduce(tensor) for tensor in inputs]
        for iteration in range(5):
            dist.barrier()
            with torch.cuda.stream(stream):
                for j, tensor in enumerate(inputs):
                    tensor.copy_((torch.arange(sizes[j], device=device) % 13 - 6).half()
                                 + rank + iteration + j)
                graph.replay()
            stream.synchronize()
            def check_graph():
                for j, out in enumerate(outputs):
                    expected = ((torch.arange(sizes[j], device=device) % 13 - 6
                                 + iteration + j) * world
                                + world * (world - 1) // 2).half()
                    torch.testing.assert_close(out, expected, atol=0, rtol=0)
            phase(gather, world, "serialized graph replay result", check_graph)
            graph_checks += len(sizes)
        if extended:
            # Queue multiple serialized replays with changed inputs and
            # independent output snapshots, without a CPU barrier per replay.
            for burst in range(8):
                pending = []
                with torch.cuda.stream(stream):
                    for j in range(8):
                        bias = ((burst*8+j)%17)-8
                        for k,tensor in enumerate(inputs):
                            tensor.copy_((torch.arange(sizes[k],device=device)%13-6+bias+rank+k).half())
                        graph.replay()
                        pending.append((bias,[out.clone() for out in outputs]))
                def check_replays():
                    stream.synchronize()
                    for bias,actuals in pending:
                        for k,out in enumerate(actuals):
                            expected=((torch.arange(sizes[k],device=device)%13-6+bias+k)*world
                                      +world*(world-1)//2).half()
                            torch.testing.assert_close(out,expected,atol=0,rtol=0)
                phase(gather,world,"queued serialized graph replay stress",check_replays)
                graph_stress_checks += len(pending)*len(sizes)
        # All replays finished; destroy the graph before collective teardown.
        del graph, outputs, inputs
        dist.barrier()
        graph_qr.close()
        if rank == 0:
            print("QuickReduce serialized graph smoke passed", flush=True)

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
    # A unilateral topology opt-in cannot stage a communicator, even if
    # the default host predicate would permit it.
    policy = "ALU_QR_ALLOW_PCIE"
    original = os.environ.get(policy)
    try:
        os.environ[policy] = "0" if rank == 1 else "1"
        rejected = new_qr()
        if not rejected.disabled:
            raise AssertionError("rank-mismatched peer policy enabled QuickReduce")
    finally:
        if original is None:
            os.environ.pop(policy, None)
        else:
            os.environ[policy] = original

    # For the experimental path independently record the default host
    # predicate result; no opt-in means no bypass.
    default_route = None
    if expected_peer:
        from vllm.platforms import current_platform
        local = int(current_platform.visible_device_id_to_physical_device_id(ordinal))
        members = phase(gather, world, "default host physical inventory", lambda: local)
        host_votes = phase(gather, world, "default host predicate",
                           lambda: bool(current_platform.is_fully_connected(members)))
        try:
            os.environ[policy] = "0"
            default = new_qr()
            expected_default = all(host_votes)
            if default.disabled == expected_default or default._peer_mode:
                raise AssertionError("default route differs from host predicate")
            default_route = "host-clique" if expected_default else "rejected"
            default.close()
        finally:
            if original is None:
                os.environ.pop(policy, None)
            else:
                os.environ[policy] = original

    rollback_checks = []
    wrong_tensor_device_rejected = False
    recovery_checked = False
    if extended:
        # Deliberate, bounded exceptions at Python lifecycle boundaries after
        # REAL native allocation/export or binding. Do not pass corrupted IPC
        # handles to the driver. This is not a mid-import HIP fault injection.
        class StageFault(QuickAllReduce):
            def _stage(self):
                handle = super()._stage()
                if self.rank == 1:
                    raise RuntimeError("C16.12 injected post-export rejection")
                return handle

        class BindFault(QuickAllReduce):
            def _bind(self,handles):
                super()._bind(handles)
                if self.rank == 1:
                    raise RuntimeError("C16.12 injected post-bind rejection")

        for cls,label in ((StageFault,"post-export"),(BindFault,"post-bind")):
            rejected = new_qr(cls)
            def check_rollback():
                if not rejected.disabled or rejected._ipc_ptr != 0:
                    raise AssertionError("native rollback did not release communicator")
            phase(gather,world,"physical lifecycle rollback "+label,check_rollback)
            rollback_checks.append(label)

        wrong = new_qr()
        if wrong.disabled:
            raise RuntimeError("fresh wrong-device negative-control communicator disabled")
        # Every rank intentionally rejects locally BEFORE any native launch.
        bad = torch.zeros(8,device=torch.device(f"cuda:{(ordinal+1)%world}"),dtype=torch.float16)
        def check_wrong_tensor():
            try:
                wrong.quick_all_reduce(bad)
            except RuntimeError as exc:
                if "selected GPU" not in str(exc) or not wrong._poisoned:
                    raise
                return
            raise AssertionError("wrong-device tensor was accepted")
        phase(gather,world,"wrong tensor device rejection",check_wrong_tensor)
        wrong.close()
        wrong_tensor_device_rejected = True
        recovered = new_qr()
        if recovered.disabled:
            raise RuntimeError("fresh communicator after clean rollback is disabled")
        x=torch.full((16392,),rank+1,device=device,dtype=torch.float16)
        y=recovered.quick_all_reduce(x)
        def check_recovery():
            torch.cuda.synchronize(device)
            torch.testing.assert_close(y,torch.full_like(y,world*(world+1)//2),atol=0,rtol=0)
        phase(gather,world,"fresh group after clean rollback",check_recovery)
        recovered.close()
        recovery_checked = True

    dist.destroy_process_group(rccl)
    rank_receipts = phase(gather, world, "final smoke receipt", lambda: {
        "rank": rank, "visible_ordinal": ordinal, "pci_identity": pci_identity,
        "route": "experimental-peer" if expected_peer else "host-clique",
        "peer_probe_rounds": peer_probe_rounds, "graph_probe_rounds": graph_probe_rounds,
        "exact_cases": exact_cases, "fractional_cases": len(fractional),
        "graph_checks": graph_checks, "disable_rejected": True,
        "mixed_policy_rejected": True, "default_route": default_route,
        "stress_checks": stress_checks, "graph_stress_checks": graph_stress_checks,
        "rollback_checks": rollback_checks, "wrong_current_device_checked": wrong_current_device_checked,
        "wrong_tensor_device_rejected": wrong_tensor_device_rejected, "recovery_checked": recovery_checked,
    })
    dist.destroy_process_group()
    if rank == 0:
        report = {"schema": 1, "status": "passed", "world": world, "extended": extended,
                  "seed": 160034, "rank_receipts": rank_receipts,
                  "fractional": fractional, "latency_observations": timings,
                  "rounding_unit": unit, "forward_error_gamma": gamma}
        if os.environ.get("ALU_QR_REPORT"):
            with open(os.environ["ALU_QR_REPORT"], "x", encoding="utf-8") as stream:
                json.dump(report, stream, indent=2, allow_nan=False)
                stream.write("\n")
        print(json.dumps(report, allow_nan=False), flush=True)
        print("QuickReduce smoke passed", flush=True)


if __name__ == "__main__":
    main()
