# SPDX-License-Identifier: GPL-3.0-only
"""CPU-group lifecycle protocol; no torch/vLLM dependency.

A local failure becomes a vote, not a rank-local return. A failed collective
or failed rollback is fatal: never free an exporter on uncertain peer state.
"""
from __future__ import annotations


class StageRejected(RuntimeError):
    """Every participant has observed the same unsuccessful phase."""


class CollectiveFailure(RuntimeError):
    """Agreement or safe cleanup cannot be established; restart the group."""


def phase(gather, world, name, local):
    """Execute local work and exchange its outcome in group-rank order."""
    try:
        vote = (True, local(), "")
    except Exception as exc:
        vote = (False, None, f"{type(exc).__name__}: {exc}")
    try:
        votes = gather(vote)
    except Exception as exc:
        raise CollectiveFailure(f"QuickReduce {name}: agreement failed") from exc
    if (not isinstance(votes, list) or len(votes) != world or
            any(not isinstance(v, tuple) or len(v) != 3 or
                type(v[0]) is not bool or not isinstance(v[2], str)
                for v in votes)):
        raise CollectiveFailure(f"QuickReduce {name}: invalid vote exchange")
    failures = [f"rank {i}: {v[2]}" for i, v in enumerate(votes) if not v[0]]
    if failures:
        raise StageRejected(f"{name}: " + "; ".join(failures))
    return [v[1] for v in votes]


def release(gather, world, quiesce, close_peers, destroy):
    """Every exporter survives until every importer has closed successfully."""
    for name, action in (("quiesce", quiesce), ("close imports", close_peers),
                         ("release exporters", destroy)):
        try:
            phase(gather, world, name, action)
        except StageRejected as exc:
            raise CollectiveFailure(f"QuickReduce cleanup failed; restart group: {exc}") from exc


def establish(gather, world, stage, bind, quiesce, close_peers, destroy, probe=None):
    """Stage/export, bind and optionally probe; roll back only safe rejection."""
    try:
        handles = phase(gather, world, "stage/export", stage)
        phase(gather, world, "bind imports", lambda: bind(handles))
        if probe is not None:
            for round_no in range(1, 5):
                try:
                    results = phase(gather, world, f"peer probe {round_no}",
                                    lambda: probe(round_no))
                except StageRejected as exc:
                    # A device/launch exception after probe submission may
                    # leave a peer or queue unsafe. Restart, never fall back.
                    raise CollectiveFailure("QuickReduce peer probe execution failed; restart group") from exc
                if any(result is not True for result in results):
                    raise StageRejected(f"peer probe {round_no}: data/ordering check rejected")
    except StageRejected:
        release(gather, world, quiesce, close_peers, destroy)
        raise


def select_peer_mode(votes):
    """A single opt-in or ambiguous vote cannot change the collective route."""
    if not votes or any(type(v) is not bool for v in votes) or len(set(votes)) != 1:
        raise ValueError("ranks must agree on experimental peer-link policy")
    return votes[0]


def validate_members(members, boundary):
    """Shared vote data: kernel boot ID, physical ID, PCI BDF, ABI, capacity, threshold, serialized graph mode."""
    if not members or any(not isinstance(m, tuple) or len(m) != 7 for m in members):
        raise ValueError("invalid member metadata")
    boot, physical, pci, abi, capacities, thresholds, graph_modes = zip(*members)
    if not all(isinstance(b, str) and b for b in boot) or len(set(boot)) != 1:
        raise ValueError("group must share one host kernel")
    if (any(type(p) is not int or p < 0 for p in physical) or
            len(set(physical)) != len(members) or
            any(not isinstance(p, str) or not p for p in pci) or
            len(set(pci)) != len(members)):
        raise ValueError("distinct physical GPU identities required")
    if any(type(a) is not int or a != 4 for a in abi):
        raise ValueError("matching lifecycle ABI 4 required")
    if any(type(c) is not int or c < boundary for c in capacities):
        raise ValueError("native capacity is below routing boundary")
    if any(type(t) is not int or t < 0 or t > min(capacities) // 2
           for t in thresholds) or len(set(thresholds)) != 1:
        raise ValueError("ranks must agree on two-shot threshold")
    if any(type(g) is not bool for g in graph_modes) or len(set(graph_modes)) != 1:
        raise ValueError("ranks must agree on serialized graph policy")
    return list(physical)


def wire_eligible(numel, element_size, is_fp16, boundary):
    """Only collective-invariant metadata decides the route."""
    return bool(is_fp16 and numel > 0 and element_size == 2 and
                numel * element_size <= boundary and numel * element_size % 16 == 0)
